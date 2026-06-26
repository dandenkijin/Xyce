//-------------------------------------------------------------------------
//   Copyright 2002-2026 National Technology & Engineering Solutions of
//   Sandia, LLC (NTESS).  Under the terms of Contract DE-NA0003525 with
//   NTESS, the U.S. Government retains certain rights in this software.
//
//   This file is part of the Xyce(TM) Parallel Electrical Simulator.
//
//   Xyce(TM) is free software: you can redistribute it and/or modify
//   it under the terms of the GNU General Public License as published by
//   the Free Software Foundation, either version 3 of the License, or
//   (at your option) any later version.
//
//   Xyce(TM) is distributed in the hope that it will be useful,
//   but WITHOUT ANY WARRANTY; without even the implied warranty of
//   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//   GNU General Public License for more details.
//
//   You should have received a copy of the GNU General Public License
//   along with Xyce(TM).
//   If not, see <http://www.gnu.org/licenses/>.
//-------------------------------------------------------------------------

//-----------------------------------------------------------------------------
//
// Purpose        : Tpetra Operator for HB block Jacobi preconditioner.
//                  Migrated from HBBlockJacobiEpetraOperator for Trilinos 17.x.
//
// Creator       : Migrated from Epetra for Trilinos 17.x compatibility
//
// Creation Date  : 2026
//
//-----------------------------------------------------------------------------

// ---------- Standard Includes ----------
#include <Xyce_config.h>

// ----------   Xyce Includes ----------

#include <N_ERH_ErrorMgr.h>
#include <N_LAS_HBBlockJacobiTpetraOperator.h>
#include <N_LAS_HBBuilder.h>
#include <N_LAS_BlockVector.h>
#include <N_LAS_TpetraMultiVector.h>
#include <N_LAS_TpetraVector.h>
#include <N_LAS_TpetraHelpers.h>
#include <N_PDS_ParMap.h>
#include <N_PDS_TpetraParMap.h>
#include <N_PDS_Comm.h>
#include <N_UTL_Math.h>
#include <N_LAS_BlockSystemHelpers.h>

// ----------   Trilinos Includes ----------

#include <Teuchos_RCP.hpp>
#include <Tpetra_Map.hpp>
#include <Tpetra_MultiVector.hpp>
#include <Tpetra_Import.hpp>
#include <Tpetra_Export.hpp>
#include <Amesos2.hpp>

using Teuchos::RCP;

namespace Xyce {
namespace Linear {

//-----------------------------------------------------------------------------
// Function      : HBBlockJacobiTpetraOperator::HBBlockJacobiTpetraOperator
// Purpose       : Constructor
// Special Notes :
// Scope         : Public
// Creator       : Migrated for Trilinos 17.x
// Creation Date : 2026
//-----------------------------------------------------------------------------
HBBlockJacobiTpetraOperator::HBBlockJacobiTpetraOperator()
{
  isInitialized_ = false;
}

//-----------------------------------------------------------------------------
// Function      : HBBlockJacobiTpetraOperator::~HBBlockJacobiTpetraOperator
// Purpose       : Destructor
// Special Notes :
// Scope         : Public
// Creator       : Migrated for Trilinos 17.x
// Creation Date : 2026
//-----------------------------------------------------------------------------
HBBlockJacobiTpetraOperator::~HBBlockJacobiTpetraOperator()
{
}

//-----------------------------------------------------------------------------
// Function      : HBBlockJacobiTpetraOperator::initialize
// Purpose       : Initialization
// Special Notes : Migrated from Epetra to Tpetra for Trilinos 17.x
// Scope         : Public
// Creator       : Migrated for Trilinos 17.x
// Creation Date : 2026
//-----------------------------------------------------------------------------
void HBBlockJacobiTpetraOperator::initialize(
      const std::vector<Teuchos::RCP<Amesos2::Solver<TpetraCrsMatrix,TpetraMultiVector>>>& amesos2Solvers,
      const Teuchos::RCP<Loader::HBLoader>& hbLoader,
      const Teuchos::RCP<HBBuilder>& hbBuilder,
      const std::vector<double>& freqs,
      const std::pair<int,int>& localRange,
      const int N,
      const bool hbOsc
    )
{
  amesos2Ptr_ = amesos2Solvers;
  hbLoader_ = hbLoader;
  hbBuilder_ = hbBuilder;
  freqs_ = freqs;
  myN_ = localRange;
  hbOsc_ = hbOsc;
  N_ = N;
  M_ = (freqs.size()-1)/2;

  // Get a sum of all the augmented rows.
  int tmpSize = (hbBuilder_->getAugmentedLIDs()).size();
  hbBuilder_->getPDSComm()->sumAll( &tmpSize, &numAugRows_, 1 );

  // Store the domain/range map from the builder's solution map
  Teuchos::RCP<Parallel::TpetraParMap> t_map =
    Teuchos::rcp_dynamic_cast<Parallel::TpetraParMap>(hbBuilder_->getSolutionMap());
  tpetraMap_ = t_map->tpetraMap();

  // Determine number of time-domain variables: n = (globalRows - numAugRows) / (2*N_)
  int globalRows = tpetraMap_->getGlobalNumElements();
  int n = (globalRows - numAugRows_) / (2 * N_);

  // Create per-block RHS and solution vectors.
  // Each block matrix has 2*n rows (real + imaginary for each time-domain variable).
  int numBlocks = myN_.second - myN_.first;
  blockRHS_.resize(numBlocks);
  blockSoln_.resize(numBlocks);
  for (int i = 0; i < numBlocks; ++i)
  {
    blockRHS_[i] = Teuchos::rcp( new TpetraMultiVector(tpetraMap_, 1) );
    blockSoln_[i] = Teuchos::rcp( new TpetraMultiVector(tpetraMap_, 1) );
  }

#ifdef Xyce_PARALLEL_MPI
  int numProcs = hbBuilder_->getPDSComm()->numProc();
  if (numProcs > 1)
  {
    // Build serial maps: each processor gets a map with all GIDs on itself.
    // This is the Tpetra equivalent of Epetra_Util::Create_Root_Map.
    serialTpetraMap_.resize(numProcs);
    serialImporter_.resize(numProcs);

    // Build a root map for each processor: all GIDs assigned to that processor.
    // Get the communicator and total number of elements.
    int numGlobal = tpetraMap_->getGlobalNumElements();
    Teuchos::RCP<const Teuchos::Comm<int>> comm = tpetraMap_->getComm();

    // Build a contiguous list of all GIDs [0, 1, ..., numGlobal-1]
    // (assumes the original map is contiguous; if not, we'd need to gather)
    Teuchos::Array<GO> allGIDs(numGlobal);
    for (int i = 0; i < numGlobal; ++i)
      allGIDs[i] = (GO)i;

    for (int proc = 0; proc < numProcs; ++proc)
    {
      serialTpetraMap_[proc] = Teuchos::rcp(
        new TpetraMap(Teuchos::OrdinalTraits<GO>::invalid(), allGIDs(), 0, comm));
    }
  }
#endif

  isInitialized_ = true;
}

//-----------------------------------------------------------------------------
// Function      : HBBlockJacobiTpetraOperator::apply
// Purpose       : Apply the block Jacobi preconditioner: Y = M^{-1} * X
// Special Notes : Migrated from Epetra to Tpetra for Trilinos 17.x.
//                 Uses Amesos2 solve(X*, B*) overload.
// Scope         : Public
// Creator       : Migrated for Trilinos 17.x
// Creation Date : 2026
//-----------------------------------------------------------------------------
void HBBlockJacobiTpetraOperator::apply(const TpetraMultiVector& X, TpetraMultiVector& Y) const
{
  if (!isInitialized_)
  {
    std::string msg = "HBBlockJacobiTpetraOperator::apply:  I'm not initialized!";
    Report::DevelFatal0() << msg;
  }

  int numProcs = hbBuilder_->getPDSComm()->numProc();
  int myPID = hbBuilder_->getPDSComm()->procID();

  // Zero out Y
  Y.putScalar(0.0);

  // Determine number of time-domain variables.
  int n = (X.getGlobalLength() - numAugRows_) / (2 * N_);
  int size = freqs_.size();

  // If running in parallel, gather to serial vectors for block solve.
  Teuchos::RCP<TpetraMultiVector> serialX, serialY;

  if (numProcs > 1)
  {
    // Create the importer if we don't have one yet
    if ( Teuchos::is_null( serialImporter_[myPID] ) )
    {
      serialX = Teuchos::rcp( new TpetraMultiVector( serialTpetraMap_[myPID], X.getNumVectors() ) );
      serialY = Teuchos::rcp( new TpetraMultiVector( serialTpetraMap_[myPID], Y.getNumVectors() ) );
      serialImporter_[myPID] = Teuchos::rcp( new TpetraImport( serialTpetraMap_[myPID], X.getMap() ) );
    }

    // Copy all the RHS vectors to serial X.
    serialX->doImport( X, *serialImporter_[myPID], Tpetra::INSERT );
  }

  Teuchos::RCP<const TpetraMultiVector> x_col;
  Teuchos::RCP<TpetraMultiVector> y_col;

  for (int nB = myN_.first; nB < myN_.second; ++nB)
  {
    int blockIdx = nB - myN_.first;

    for (int i = 0; i < X.getNumVectors(); ++i)
    {
      if (numProcs > 1)
      {
        x_col = serialX->getVector(i);
        y_col = serialY->getVectorNonConst(i);
      }
      else
      {
        x_col = X.getVector(i);
        y_col = Y.getVectorNonConst(i);
      }

      // Get data views for direct access
      Teuchos::ArrayRCP<const Scalar> x_data = x_col->getData(0);
      Teuchos::ArrayRCP<Scalar> rhs_data = blockRHS_[blockIdx]->getDataNonConst(0);

      // Extract frequency-domain data into RHS for block nB.
      // The real equivalent form stores real/imaginary parts interleaved:
      // index j*(2*N_) + 2*nB     = real part of variable j at frequency nB
      // index j*(2*N_) + 2*nB + 1 = imaginary part of variable j at frequency nB
      for (int j = 0; j < n; ++j)
      {
        rhs_data[2*j]   = x_data[j*(2*N_) + 2*nB];         // real part
        rhs_data[2*j+1] = x_data[j*(2*N_) + 2*nB + 1];     // imaginary part
      }

      // Solve the block using Amesos2: solve(X*, B*) modifies X in-place
      amesos2Ptr_[blockIdx]->solve(
        blockSoln_[blockIdx].get(), blockRHS_[blockIdx].get());

      // Get the solution data
      Teuchos::ArrayRCP<const Scalar> soln_data = blockSoln_[blockIdx]->getData(0);
      Teuchos::ArrayRCP<Scalar> y_data = y_col->getDataNonConst(0);

      int nB2 = size - nB;
      for (int j = 0; j < n; ++j)
      {
        // Copy positive frequency solution
        y_data[j*(2*N_) + 2*nB]     = soln_data[j];
        y_data[j*(2*N_) + 2*nB + 1] = soln_data[n + j];

        if (nB)
        {
          // Copy negative frequency solution for nonzero frequency (conjugate)
          y_data[j*(2*N_) + 2*nB2]     = soln_data[j];
          y_data[j*(2*N_) + 2*nB2 + 1] = -soln_data[n + j];
        }
      }
    }
  }

  // Return all the solutions back to Y, if running in parallel.
  if (numProcs > 1)
  {
    // Make sure the resulting vector is zeros, since this is the target.
    Y.putScalar( 0.0 );

    // Export from serial Y back to distributed Y using ADD mode
    Teuchos::RCP<TpetraExport> scatterExporter =
      Teuchos::rcp( new TpetraExport( serialTpetraMap_[myPID], Y.getMap() ) );
    Y.doExport( *serialY, *scatterExporter, Tpetra::ADD );

    // Wait for everyone else before moving on.
    hbBuilder_->getPDSComm()->barrier();
  }
}

//-----------------------------------------------------------------------------
// Function      : HBBlockJacobiTpetraOperator::ApplyBlockJacobiMV
// Purpose       : Apply block Jacobi preconditioner using Amesos2 solvers.
// Special Notes : Migrated from Epetra to Tpetra for Trilinos 17.x.
//                 Uses Xyce MultiVector interface (called by HBBlockJacobiPrecond::apply).
// Scope         : Public
// Creator       : Migrated for Trilinos 17.x
// Creation Date : 2026
//-----------------------------------------------------------------------------
int HBBlockJacobiTpetraOperator::ApplyBlockJacobiMV(
  const MultiVector& X,
  MultiVector& Y
  ) const
{
  // Cast to TpetraVectorAccess to get Tpetra objects
  const TpetraVectorAccess* e_X = dynamic_cast<const TpetraVectorAccess*>( &X );
  TpetraVectorAccess* e_Y = dynamic_cast<TpetraVectorAccess*>( &Y );

  if (!e_X || !e_Y)
  {
    Xyce::Report::DevelFatal0().in("HBBlockJacobiTpetraOperator::ApplyBlockJacobiMV")
      << "Vectors are not TpetraVector instances!";
    return -1;
  }

  // Use the Tpetra apply method
  apply(e_X->tpetraObj(), e_Y->tpetraObj());

  return 0;
}

} // namespace Linear
} // namespace Xyce
