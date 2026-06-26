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

//-------------------------------------------------------------------------
//
// Purpose        : Implementation file for the Iterative linear solver
//                  interface.
//
// Special Notes  :
//
// Creator        : Heidi K. Thornquist, SNL, Electrical & Microsystem Modeling
//
// Creation Date  : 11/11/08
//
//
//
//
//-------------------------------------------------------------------------

// ---------- Standard Includes ----------

#include <Xyce_config.h>

#include <sstream>

// ----------   Xyce Includes   ----------


#include <N_LAS_HBBlockJacobiPrecond.h>
#include <N_LAS_HBBlockJacobiTpetraOperator.h>
#include <N_LAS_HBBuilder.h>
#include <N_LOA_HBLoader.h>
#include <N_MPDE_State.h>

#include <N_LAS_MultiVector.h>
#include <N_LAS_BlockVector.h>
#include <N_LAS_Matrix.h>
#include <N_LAS_Graph.h>
#include <N_LAS_FilteredMatrix.h>

#include <N_LAS_Problem.h>
#include <N_LAS_Builder.h>
#include <N_LAS_System.h>
#include <N_LAS_SystemHelpers.h>
#include <N_LOA_Loader.h>

#include <N_UTL_Timer.h>
#include <N_UTL_Math.h>
#include <N_UTL_FeatureTest.h>

#include <N_ERH_ErrorMgr.h>

#include <N_PDS_TpetraParMap.h>
#include <N_PDS_TpetraMPIComm.h>
#include <N_PDS_TpetraSerialComm.h>
#include <N_PDS_Comm.h>

#include <Teuchos_RCP.hpp>
#include <Teuchos_ParameterList.hpp>
#include <Kokkos_Core.hpp>
#include <Tpetra_Map.hpp>
#include <Tpetra_CrsGraph.hpp>
#include <Tpetra_CrsMatrix.hpp>
#include <Tpetra_MultiVector.hpp>
#include <Tpetra_Import.hpp>
#include <Tpetra_Export.hpp>
#include <Tpetra_Operator.hpp>
#include <Amesos2.hpp>
#include <Amesos2_Solver.hpp>
#include <Amesos2_Factory.hpp>

#ifdef Xyce_PARALLEL_MPI
#include <Teuchos_DefaultMpiComm.hpp>
#include <Teuchos_DefaultSerialComm.hpp>
#include <mpi.h>
#endif

using Teuchos::RCP;
using Teuchos::rcp;

namespace Xyce {
namespace Linear {

using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraMap = Tpetra::Map<LO,GO,Node>;
using TpetraImport = Tpetra::Import<LO,GO,Node>;
using TpetraExport = Tpetra::Export<LO,GO,Node>;
using TpetraCrsGraph = Tpetra::CrsGraph<LO,GO,Node>;
using TpetraCrsMatrix = Tpetra::CrsMatrix<Scalar,LO,GO,Node>;
using TpetraMultiVector = Tpetra::MultiVector<Scalar,LO,GO,Node>;
using TpetraOperator = Tpetra::Operator<Scalar,LO,GO,Node>;

//-----------------------------------------------------------------------------
// Function      : HBBlockJacobiPrecond::HBBlockJacobiPrecond
// Purpose       : Constructor
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 11/11/08
//-----------------------------------------------------------------------------
HBBlockJacobiPrecond::HBBlockJacobiPrecond(
  Linear::Builder &builder)
  : Preconditioner(),
    isCorrected_(false),
    hbOsc_(false),
    builder_(builder)
{
  setDefaultOptions();
}

//-----------------------------------------------------------------------------
// Function      : HBBlockJacobiPrecond::setDefaultOptions
// Purpose       : resets options
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 11/11/08
//-----------------------------------------------------------------------------
bool HBBlockJacobiPrecond::setDefaultOptions()
{
  return true;
}

//-----------------------------------------------------------------------------
// Function      : HBBlockJacobiPrecond::setOptions
// Purpose       : sets options and params from modelblock
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 11/11/08
//-----------------------------------------------------------------------------
bool HBBlockJacobiPrecond::setOptions( const Util::OptionBlock & OB )
{
  // Set the parameters from the list
  Util::ParamList::const_iterator it_tpL = OB.begin();
  Util::ParamList::const_iterator end_tpL = OB.end();
  for (; it_tpL != end_tpL; ++it_tpL)
    {
      this->setParam( *it_tpL );
    }

  // store for restart of solver_
  options_ = Teuchos::rcp( &OB, false );

  return true;
}

//-----------------------------------------------------------------------------
// Function      : HBBlockJacobiPrecond::setParam
// Purpose       : sets options
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 11/11/08
//-----------------------------------------------------------------------------
bool HBBlockJacobiPrecond::setParam( const Util::Param & param )
{
  std::string uTag = param.uTag();

  // Check if the one-step correction should be used.
  if (uTag=="BLOCK_JACOBI_CORRECTED")
  {
    isCorrected_ = static_cast<bool> (param.getImmutableValue<int>());
  }

  return true;
}

//-----------------------------------------------------------------------------
// Function      : HBBlockJacobiPrecond::initGraph
// Purpose       : Initialize the graph using information from the System
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 12/11/08
//-----------------------------------------------------------------------------
bool HBBlockJacobiPrecond::initGraph( const Teuchos::RCP<Problem> & problem )
{
  // Generate the graph of each real equivalent form and then generate
  // empty linear systems for each frequency.
  RCP<Matrix> appdQdx = rcp( builder_.createMatrix() );
  RCP<Matrix> appdFdx = rcp( builder_.createMatrix() );

  // Relate the conductance and inductance matrices:
  // G(t) = df/dx(x(t))
  // C(t) = dq/dx(x(t))
  // Compute:  (omega*i*j*C_bar + G_bar)^{-1} for i=0,1,...,M,-M,...,-1
  //           using real equivalent form K_1 = [G_bar -i*omega*C_bar; i*omega*C_bar G_bar]

  // Generate the new real equivalent graph
  RCP<Parallel::ParMap> origMap = builder_.getSolutionMap();
  const Xyce::Parallel::Communicator& comm = origMap->pdsComm();
  int origLocalRows = origMap->numLocalEntities();
  int origGlobalRows = origMap->numGlobalEntities();
  int refRows = 2*origLocalRows;
  std::vector<GO> rowIdxs( refRows );
  RCP<Parallel::TpetraParMap> t_origMap = Teuchos::rcp_dynamic_cast<Parallel::TpetraParMap>(origMap);
  // Copy GIDs from the source map — Tpetra 17 removed getGlobalElements() with no args
  Teuchos::RCP<const TpetraMap> tpetraMapConst = t_origMap->tpetraMap();
  LO numLocal = tpetraMapConst->getLocalNumElements();
  std::vector<LO> localIdxs(numLocal);
  for (LO i = 0; i < numLocal; ++i) localIdxs[i] = i;
  std::vector<GO> origGIDs(numLocal);
  tpetraMapConst->getGlobalElements(localIdxs.data(), numLocal, origGIDs.data());
  Teuchos::ArrayView<const GO> origIdxs(origGIDs.data(), numLocal);
  for (int i=0; i<origLocalRows; ++i)
  {
    rowIdxs[i] = origIdxs[i];
    rowIdxs[origLocalRows+i] = origIdxs[i] + origGlobalRows;
  }
  // Get the Teuchos comm from the TpetraParMap's pdsComm (which is TpetraMPIComm or TpetraSerialComm)
  const Xyce::Parallel::Communicator& pdsComm = t_origMap->pdsComm();
  // Get the Teuchos comm from the base class
  const Teuchos::Comm<int>& teuchosCommRef = pdsComm.teuchosComm();
  Teuchos::RCP<const Teuchos::Comm<int>> teuchosCommRcp = Teuchos::rcpFromRef(teuchosCommRef);
  tpetraMap_ = rcp(new TpetraMap( (GO)refRows, rowIdxs.data(), (LO)rowIdxs.size(), (GO)0, teuchosCommRcp ));

  // Count up the number of nonzero entries for the 2x2 block matrix.
  std::vector<size_t> refNNZs(refRows);
  maxRefNNZs_ = 0;
  for ( int i=0; i<origLocalRows; ++i ) {
    refNNZs[i] = appdQdx->getLocalRowLength(i) + appdFdx->getLocalRowLength(i);
    refNNZs[origLocalRows+i] = refNNZs[i];
    if ((int)refNNZs[i] > maxRefNNZs_) maxRefNNZs_ = (int)refNNZs[i];
  }
  tpetraGraph_ = rcp(new TpetraCrsGraph( tpetraMap_, refNNZs ));

  // Communicate the maximum number of nonzeros for all processors.
  int tmpMaxNNZs = maxRefNNZs_;
  comm.sumAll( &tmpMaxNNZs, &maxRefNNZs_, 1 );

  // Put together the indices for each row and insert them into the graph.
  int tmpNNZs=0, tmpNNZs2=0;
  std::vector<double> tmpCoeffs(maxRefNNZs_);
  std::vector<GO> refIdxs(maxRefNNZs_);
  std::vector<GO> refIdxs2(maxRefNNZs_);
  Teuchos::Array<GO> goIdxs;

   for ( int i=0; i<origLocalRows; ++i ) {

    // Get the indices for the first block of the matrix (G_bar)
     appdFdx->getRowCopy( (long long)rowIdxs[i], maxRefNNZs_, tmpNNZs, tmpCoeffs.data(), refIdxs.data() );

    // Get the indices for the third block of the matrix (C_bar)
     appdQdx->getRowCopy( (long long)rowIdxs[i], maxRefNNZs_, tmpNNZs2, tmpCoeffs.data(), refIdxs2.data() );

    // Insert the indices for the third block into refIdxs, as they are the indices of the second block
    for (int j=0; j<tmpNNZs2; ++j) {
      refIdxs[tmpNNZs+j] = refIdxs2[j]+origGlobalRows;
    }
    goIdxs.resize(refNNZs[i]);
    for (int j=0; j<refNNZs[i]; ++j) goIdxs[j] = (GO)refIdxs[j];
    tpetraGraph_->insertGlobalIndices( rowIdxs[i], goIdxs );

    // Insert the indices for the first block into refIdxs2, as they are the indices of the fourth block
    for (int j=0; j<tmpNNZs; ++j) {
      refIdxs2[tmpNNZs2+j] = refIdxs[j]+origGlobalRows;
    }
    goIdxs.resize(refNNZs[origLocalRows+i]);
    for (int j=0; j<refNNZs[origLocalRows+i]; ++j) goIdxs[j] = (GO)refIdxs2[j];
    tpetraGraph_->insertGlobalIndices( rowIdxs[origLocalRows+i], goIdxs );
  }
  tpetraGraph_->fillComplete();

  int numProcs = comm.numProc();
  int myPID = comm.procID();

  // Get the Fourier series information and generate the Epetra_LinearSystems.
  RCP<BlockVector> bXt = hbBuilderPtr_->createTimeDomainBlockVector();
  N_ = bXt->blockCount();
  M_ = (int)((N_-1)/2);

  if (numProcs > 1)
  {
    // Create the serial maps for all processors.
    // NOTE:  Yes, there must be as many maps/importers/graphs as processors.
    serialTpetraMap_.resize( numProcs );
    serialImporter_.resize( numProcs );
    serialGraph_.resize( numProcs );

    // Determine how many linear systems this processor will manage.
    int nOverP = (M_+1)/numProcs;
    if (nOverP > 0)
    {
      beginN_ = myPID*nOverP;
      endN_ = (myPID+1)*nOverP;
      if ( (M_+1)%numProcs && myPID==(numProcs-1))
        endN_ += (M_+1)%numProcs;
    }
    else
    {
      if (myPID < M_+1)
      {
        beginN_ = myPID;
        endN_ = myPID+1;
      }
      else
        beginN_ = endN_ = -1;
    }

    for (int proc = 0; proc < numProcs; ++proc )
    {
      // Create a serial map for each processor by gathering all GIDs to that processor
      GO numGlobal = tpetraMap_->getGlobalNumElements();
      std::vector<GO> allGIDs(numGlobal);
      for (LO i=0; i<(LO)numGlobal; ++i)
        allGIDs[i] = tpetraMap_->getGlobalElement(i);

      // Split GIDs evenly across processors
      int nOverP = numGlobal / numProcs;
      int remainder = numGlobal % numProcs;
      GO startIdx = 0;
      for (int p = 0; p < proc; ++p) startIdx += nOverP + (p < remainder ? 1 : 0);
      GO endIdx = startIdx + nOverP + (proc < remainder ? 1 : 0);
      std::vector<GO> procGIDs(allGIDs.begin()+startIdx, allGIDs.begin()+endIdx);

      serialTpetraMap_[proc] = Teuchos::rcp( new TpetraMap( (GO)procGIDs.size(), procGIDs.data(), (LO)procGIDs.size(), (GO)0, tpetraMap_->getComm() ) );
      serialImporter_[proc] = Teuchos::rcp( new TpetraImport( serialTpetraMap_[proc], tpetraMap_ ) );
      serialGraph_[proc] = Teuchos::rcp( new TpetraCrsGraph( serialTpetraMap_[proc], (size_t)0 ) );
      serialGraph_[proc]->doImport( *tpetraGraph_, *serialImporter_[proc], Tpetra::INSERT );
      serialGraph_[proc]->fillComplete();
    }

    // Get the GID list from the serial map, so the split map has the same order of GIDs in parallel.
    int numAll = serialTpetraMap_[myPID]->getGlobalNumElements();
    gidList_.resize( numAll );
    for (int i=0; i<numAll; i++)
    {
      gidList_[i] = serialTpetraMap_[myPID]->getGlobalElement(i);
    }

    // Now split the communicator so that each processor solves their own linear systems.
#ifdef Xyce_PARALLEL_MPI
    MPI_Comm splitComm;
    Teuchos::RCP<const Teuchos::MpiComm<int>> mpiComm =
      Teuchos::rcp_dynamic_cast<const Teuchos::MpiComm<int>>( tpetraMap_->getComm() );
    MPI_Comm rawMpiComm = *(mpiComm->getRawMpiComm());
    MPI_Comm_split( rawMpiComm, myPID, myPID, &splitComm);

    int n=0, maxLen=serialGraph_[myPID]->getLocalNumEntries();
    std::vector<LO> lIdxs( maxLen );
    std::vector<GO> gIdxs( maxLen );
    Teuchos::RCP<const Teuchos::MpiComm<int>> singleComm( new Teuchos::MpiComm<int>( splitComm ) );
    singleMap_ = Teuchos::rcp( new TpetraMap( (GO)numAll, (GO)0, singleComm ) );
    singleGraph_ = Teuchos::rcp( new TpetraCrsGraph( singleMap_, (size_t)0 ) );
    for (int i=0; i<numAll; i++)
    {
      // Use Kokkos views for Tpetra 17 getLocalRowCopy
      TpetraCrsGraph::nonconst_local_inds_host_view_type lIdxsKokkos(lIdxs.data(), maxLen);
      size_t n = 0;
      serialGraph_[myPID]->getLocalRowCopy( i, lIdxsKokkos, n );
      for (int j=0; j<n; j++)
      {
        gIdxs[j] = gidList_[ lIdxs[j] ];
      }
      Teuchos::Array<GO> goGIDs(n);
      for (int j=0; j<n; ++j) goGIDs[j] = gIdxs[j];
      singleGraph_->insertGlobalIndices( gidList_[i], goGIDs );
    }

    singleGraph_->fillComplete();
#endif
  } 
  else
  {
    beginN_ = 0;
    endN_ = M_+1;
  }
  
  Teuchos::ParameterList amesos2Params;
  // We are always moving the system to one processor, so the solver should not check inputs to reduce overhead.
  amesos2Params.set( "TrustMe", true );
  amesos2Params.set( "IsContiguous", false );
  amesos2Params.set( "Transpose", false );

  // Generate the vectors and matrices for the N_ linear problems to be solved on the diagonal.
  // tpetraMatrix_              : object  having the same distribution as the original system.
  // serialMatrix_/serialVector_ : objects having all rows on a single processor; target for exporting dist objects.
  // singleMatrix_/singleVector_ : objects having all rows on a single processor with a split communicator.
  if (numProcs > 1)
  {
    tpetraMatrix_.resize(1);
    tpetraMatrix_[0] = Teuchos::rcp( new TpetraCrsMatrix( tpetraGraph_ ) );
    tpetraMatrix_[0]->fillComplete();

    serialVector_ = Teuchos::rcp( new TpetraMultiVector( serialTpetraMap_[myPID], 1 ) );

    // Update the importer for performing the matrix importing.
    for (int proc = 0; proc < numProcs; ++proc )
    {
      serialMatrix_ = Teuchos::rcp( new TpetraCrsMatrix( serialGraph_[proc] ) );
      serialImporter_[proc] = Teuchos::rcp( new TpetraImport( serialGraph_[proc]->getMap(), tpetraMatrix_[0]->getMap() ) );
    }

    singleMatrix_.resize(endN_-beginN_);
    amesos2Ptr_.resize(endN_-beginN_);

#ifdef Xyce_PARALLEL_MPI
    singleRHS_ = Teuchos::rcp( new TpetraMultiVector( singleMap_, 1 ) );
    singleSoln_ = Teuchos::rcp( new TpetraMultiVector( singleMap_, 1 ) );

    for (int i=0; i<endN_-beginN_; ++i) {
      singleMatrix_[i] = rcp( new TpetraCrsMatrix( singleGraph_ ) );
      singleMatrix_[i]->fillComplete();

      // Create Amesos2 solver for each frequency block
      Teuchos::RCP<Teuchos::ParameterList> params = Teuchos::parameterList(amesos2Params);
      amesos2Ptr_[i] = Amesos2::create<TpetraCrsMatrix,TpetraMultiVector>("Basker", singleMatrix_[i]);
      amesos2Ptr_[i]->setParameters( params );
      amesos2Ptr_[i]->symbolicFactorization();
    }
#endif
  }
  else
  {
    tpetraRHS_ = Teuchos::rcp( new TpetraMultiVector( tpetraMap_, 1 ) );
    tpetraSoln_ = Teuchos::rcp( new TpetraMultiVector( tpetraMap_, 1 ) );
    tpetraMatrix_.resize(M_+1);
    amesos2Ptr_.resize(M_+1);

    for (int i=0; i<M_+1; ++i) {
      tpetraMatrix_[i] = rcp( new TpetraCrsMatrix( tpetraGraph_ ) );
      tpetraMatrix_[i]->fillComplete();

      // Create Amesos2 solver for each frequency block
      Teuchos::RCP<Teuchos::ParameterList> params = Teuchos::parameterList(amesos2Params);
      amesos2Ptr_[i] = Amesos2::create<TpetraCrsMatrix,TpetraMultiVector>("Basker", tpetraMatrix_[i]);
      amesos2Ptr_[i]->setParameters( params );
      amesos2Ptr_[i]->symbolicFactorization();
    }
  }

  return true;
}

//-----------------------------------------------------------------------------
// Function      : HBBlockJacobiPrecond::initValues
// Purpose       : Initialize the values of the Epetra_LinearSystem's
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 12/11/08
//-----------------------------------------------------------------------------
bool HBBlockJacobiPrecond::initValues( const Teuchos::RCP<Problem> & problem )
{
  int size_ = freqs_.size();
  int posFreq = (size_-1)/2;

  RCP<Parallel::ParMap> origMap = builder_.getSolutionMap();
  const Xyce::Parallel::Communicator& comm = origMap->pdsComm();

  if (VERBOSE_LINEAR)
  {
    Xyce::dout() << "HBBlockJacobiPrecond::initValues: " << std::endl;
  }

  // Get matrix to contain the sum of all dQdx and dFdx
  // NOTE:  In parallel, this will contain only the nonlinear portion of dQdx and dFdx
  Teuchos::RCP<Matrix> appdQdxSum = rcp( builder_.createMatrix() );
  Teuchos::RCP<Matrix> appdFdxSum = rcp( builder_.createMatrix() );

  // Initialize memory.
  appdQdxSum->put(0.0);
  appdFdxSum->put(0.0);

  int numProcs = comm.numProc();
  int myPID = comm.procID();

  // Get the separated stored Jacobian matrices from the HB loader.
  Teuchos::RCP<FilteredMatrix>& linAppdQdx = hbLoaderPtr_->getStoreLindQdx();
  Teuchos::RCP<FilteredMatrix>& linAppdFdx = hbLoaderPtr_->getStoreLindFdx();

  std::vector<Teuchos::RCP<FilteredMatrix> >& vecNLAppdQdx = hbLoaderPtr_->getStoreNLdQdx();
  std::vector<Teuchos::RCP<FilteredMatrix> >& vecNLAppdFdx = hbLoaderPtr_->getStoreNLdFdx();

  // Get the frequency-domain Jacobian matrix entries from the HB loader.
  const std::vector< std::vector< Util::FreqMatEntry > >& linFreqdFdx =
    hbLoaderPtr_->getFreqDFDXMatrix();

  const std::vector<int>& linFreqNZRows = hbLoaderPtr_->getFreqNZLocalRows();
  std::map<int,int> linFreqNZRowMap = hbLoaderPtr_->getFreqNZLocalRowsMap();

  // Sum up dQdx and dFdx
  double periodLength = times_[N_] - times_[0];
  for( int i = 0; i < N_; ++i )
  {
    // Compute scale factor.
    double timeStep = times_[i+1] - times_[i];
    double scaleFactor = (timeStep/periodLength);      

    // Add into nonlinear dQdxSum and dFdxSum with scaling
    vecNLAppdQdx[i]->addToMatrix( *appdQdxSum, scaleFactor );
    vecNLAppdFdx[i]->addToMatrix( *appdFdxSum, scaleFactor );
  }

  // Compute Cdiff and Gdiff of nonlinear matrices, if necessary
  if (isCorrected_)
  {
    // Resize the storage for diffC and diffG.
    diffCMatrix_.resize(N_);
    diffGMatrix_.resize(N_);

    Teuchos::RCP<Matrix> tmpCMatrix = rcp( builder_.createMatrix() );
    Teuchos::RCP<Matrix> tmpGMatrix = rcp( builder_.createMatrix() );

    for( int i = 0; i < N_; ++i )
    {
      // Compute C_avg - C_i and G_avg - G_i
      // NOTE:  This is the negative of what we need, but this will be fixed in the operator.
      tmpCMatrix->put( 0.0 );
      tmpCMatrix->add( *appdQdxSum );
      vecNLAppdQdx[i]->addToMatrix( *tmpCMatrix, -1.0 );
      diffCMatrix_[i] = Teuchos::rcp( new Xyce::Linear::FilteredMatrix( tmpCMatrix.get(), &*origMap, false ) );

      tmpGMatrix->put( 0.0 );
      tmpGMatrix->add( *appdFdxSum );
      vecNLAppdFdx[i]->addToMatrix( *tmpGMatrix, -1.0 );
      diffGMatrix_[i] = Teuchos::rcp( new Xyce::Linear::FilteredMatrix( tmpGMatrix.get(), &*origMap, false ) );
    } 
  }

  // Add in linear device contributions, without scaling.
  linAppdQdx->addToMatrix( *appdQdxSum );

  // Add in linear device contributions, without scaling.
  linAppdFdx->addToMatrix( *appdFdxSum );

/*
  std::cout << "appdQdxSum = " << std::endl;
  appdQdxSum->print( std::cout );
  std::cout << "appdFdxSum = " << std::endl;
  appdFdxSum->print( std::cout );
*/
  int tmpNNZs=0;
  double cplxCoeff = 0.0;
  std::vector<double> tmpCoeffs(maxRefNNZs_), tmpCoeffs2(2*maxRefNNZs_);
  std::vector<GO> refIdxs(maxRefNNZs_);
  std::vector<GO> refIdxs2(2*maxRefNNZs_);

  // Get the values for each row of appdFdxSum/appdQdxSum and insert them into the matrix.

  // Since we are reusing this object, reinitialize it.
  if (numProcs > 1)
      tpetraMatrix_[0]->setAllToScalar(0.0);

  int origLocalRows = origMap->numLocalEntities();
  int origGlobalRows = origMap->numGlobalEntities();

  // Only solving for the positive frequencies and copying over conjugate values.
  for ( int nB=0; nB<=M_; ++nB ) 
  {
    // Compute the coefficient on the complex matrix [0,1,...,M,-M,...,-1]
    cplxCoeff = 2.0 * M_PI * freqs_[posFreq+nB];

    // Insert the entries for all four blocks of the real-equivalent form
    for ( int i=0; i<origLocalRows; ++i ) 
    {
      // Get the global ID for this row.
      int gid = tpetraMap_->getGlobalElement( i );

      // Load [G_bar -i*omega*C_bar; i*omega*C_bar G_bar]

      // Get the indices for the first block of the matrix (G_bar)
      appdFdxSum->getRowCopy( gid, maxRefNNZs_, tmpNNZs, &tmpCoeffs[0], refIdxs.data() );
      
      if (numProcs > 1)
        tpetraMatrix_[0]->sumIntoGlobalValues( (GO)gid, Teuchos::ArrayView<const GO>(refIdxs.data(), (size_t)tmpNNZs), Teuchos::ArrayView<const Scalar>(tmpCoeffs.data(), (size_t)tmpNNZs) );
      else
        tpetraMatrix_[nB]->sumIntoGlobalValues( (GO)gid, Teuchos::ArrayView<const GO>(refIdxs.data(), (size_t)tmpNNZs), Teuchos::ArrayView<const Scalar>(tmpCoeffs.data(), (size_t)tmpNNZs) );

      // Modify the indices for the fourth block
      for ( int j=0; j<tmpNNZs; ++j ) 
      {
        refIdxs[j] += origGlobalRows;
      }
      if (numProcs > 1)
        tpetraMatrix_[0]->sumIntoGlobalValues( (GO)(gid+origGlobalRows), Teuchos::ArrayView<const GO>(refIdxs.data(), (size_t)tmpNNZs), Teuchos::ArrayView<const Scalar>(tmpCoeffs.data(), (size_t)tmpNNZs) );
      else
        tpetraMatrix_[nB]->sumIntoGlobalValues( (GO)(gid+origGlobalRows), Teuchos::ArrayView<const GO>(refIdxs.data(), (size_t)tmpNNZs), Teuchos::ArrayView<const Scalar>(tmpCoeffs.data(), (size_t)tmpNNZs) );

      // Add in complex part of REF matrix if non-zero.
      if (cplxCoeff != 0.0) 
      {
        // Get the indices for the first block of the matrix (G_bar)
        appdQdxSum->getRowCopy( gid, maxRefNNZs_, tmpNNZs, &tmpCoeffs[0], refIdxs.data() );

        // Insert the second block
        for (int ii=0; ii<tmpNNZs; ++ii) { tmpCoeffs[ii] *= cplxCoeff; }
        if (numProcs > 1)
          tpetraMatrix_[0]->sumIntoGlobalValues( (GO)(gid+origGlobalRows), Teuchos::ArrayView<const GO>(refIdxs.data(), (size_t)tmpNNZs), Teuchos::ArrayView<const Scalar>(tmpCoeffs.data(), (size_t)tmpNNZs) );
        else
          tpetraMatrix_[nB]->sumIntoGlobalValues( (GO)(gid+origGlobalRows), Teuchos::ArrayView<const GO>(refIdxs.data(), (size_t)tmpNNZs), Teuchos::ArrayView<const Scalar>(tmpCoeffs.data(), (size_t)tmpNNZs) );

        // Insert the third block
        for (int ii=0; ii<tmpNNZs; ++ii) {
          tmpCoeffs[ii] *= -1.0;
          refIdxs[ii] += origGlobalRows;
        }
        if (numProcs > 1)
          tpetraMatrix_[0]->sumIntoGlobalValues( (GO)gid, Teuchos::ArrayView<const GO>(refIdxs.data(), (size_t)tmpNNZs), Teuchos::ArrayView<const Scalar>(tmpCoeffs.data(), (size_t)tmpNNZs) );
        else
          tpetraMatrix_[nB]->sumIntoGlobalValues( (GO)gid, Teuchos::ArrayView<const GO>(refIdxs.data(), (size_t)tmpNNZs), Teuchos::ArrayView<const Scalar>(tmpCoeffs.data(), (size_t)tmpNNZs) );
      }
    }

    // Insert frequency domain contributions for this frequency.
    // First collect individual entries and convert local ids to global ids.
    int numRows = linFreqNZRows.size();
    std::vector< std::vector< double > > realEntries(numRows), imagEntries(numRows);
    std::vector< std::vector< GO > > indices(numRows);
    std::vector< Util::FreqMatEntry >::const_iterator it = linFreqdFdx[nB].begin(); 
    for ( ; it != linFreqdFdx[nB].end(); it++ ) 
    {
       // Get the global ID for this row.
       int idx = linFreqNZRowMap[it->row_lid];
       int gid = appdFdxSum->getGraph()->localToGlobalColIndex( it->col_lid );
       if (gid != -1)
       {
         realEntries[idx].push_back( (*it).val.real() );
         imagEntries[idx].push_back( (*it).val.imag() );
         indices[idx].push_back( gid );
       }
    }

    // Second, sum into global values.
    for ( int i=0; i<numRows; i++ )
    {
      int gid = appdFdxSum->getGraph()->localToGlobalRowIndex( linFreqNZRows[i] );
      
      // Insert first quadrant, G
      if (numProcs > 1)
        tpetraMatrix_[0]->sumIntoGlobalValues( (GO)gid, Teuchos::ArrayView<const GO>(indices[i].data(), realEntries[i].size()), Teuchos::ArrayView<const Scalar>(realEntries[i].data(), realEntries[i].size()) );
      else
        tpetraMatrix_[nB]->sumIntoGlobalValues( (GO)gid, Teuchos::ArrayView<const GO>(indices[i].data(), realEntries[i].size()), Teuchos::ArrayView<const Scalar>(realEntries[i].data(), realEntries[i].size()) );

      // Insert second quadrant, positive C.
      if (cplxCoeff != 0.0)
      {
        if (numProcs > 1)
          tpetraMatrix_[0]->sumIntoGlobalValues( (GO)(gid+origGlobalRows), Teuchos::ArrayView<const GO>(indices[i].data(), imagEntries[i].size()), Teuchos::ArrayView<const Scalar>(imagEntries[i].data(), imagEntries[i].size()) );
        else
          tpetraMatrix_[nB]->sumIntoGlobalValues( (GO)(gid+origGlobalRows), Teuchos::ArrayView<const GO>(indices[i].data(), imagEntries[i].size()), Teuchos::ArrayView<const Scalar>(imagEntries[i].data(), imagEntries[i].size()) );
      }

      // Shift column indices for third and fourth quadrant loads and conjugate imagEntries[i].
      for ( unsigned j=0; j<indices[i].size(); ++j )
      {
        indices[i][j] += origGlobalRows;
        imagEntries[i][j] *= -1.0;
      }

      // Insert third quadrant, conjugate C.
      if (cplxCoeff != 0.0)
      {
        if (numProcs > 1)
          tpetraMatrix_[0]->sumIntoGlobalValues( (GO)gid, Teuchos::ArrayView<const GO>(indices[i].data(), imagEntries[i].size()), Teuchos::ArrayView<const Scalar>(imagEntries[i].data(), imagEntries[i].size()) );
        else
          tpetraMatrix_[nB]->sumIntoGlobalValues( (GO)gid, Teuchos::ArrayView<const GO>(indices[i].data(), imagEntries[i].size()), Teuchos::ArrayView<const Scalar>(imagEntries[i].data(), imagEntries[i].size()) );
      }

      // Insert fourth quadrant, G
      if (numProcs > 1)
        tpetraMatrix_[0]->sumIntoGlobalValues( (GO)(gid+origGlobalRows), Teuchos::ArrayView<const GO>(indices[i].data(), realEntries[i].size()), Teuchos::ArrayView<const Scalar>(realEntries[i].data(), realEntries[i].size()) );
      else
        tpetraMatrix_[nB]->sumIntoGlobalValues( (GO)(gid+origGlobalRows), Teuchos::ArrayView<const GO>(indices[i].data(), realEntries[i].size()), Teuchos::ArrayView<const Scalar>(realEntries[i].data(), realEntries[i].size()) );
    }

    // Wait for the other processors.
    tpetraMatrix_[0]->getComm()->barrier();

    // In parallel, move the current matrix information to a local processor
    if (numProcs > 1)
    {
      // Sum in any off processor contributions from the frequency-domain loading.
      tpetraMatrix_[0]->fillComplete();

      // Migrate the matrix to one processor.
      int nOverP = (M_+1) / numProcs;
      int proc = nB;
      if (nOverP > 0)
        proc = nB / nOverP;
      if (proc >= numProcs)
        proc = numProcs-1;

      // Copy distributed matrix to serial matrix via import
      serialMatrix_ = Teuchos::rcp( new TpetraCrsMatrix( serialGraph_[proc] ) );
      serialMatrix_->doImport( *tpetraMatrix_[0], *serialImporter_[proc], Tpetra::INSERT );
      serialMatrix_->fillComplete();

      if ( nB >= beginN_ && nB < endN_ )
      {
        int idx = nB - beginN_;
        int myRows = serialTpetraMap_[myPID]->getGlobalNumElements();
        for (int i=0; i<myRows; i++)
        {
          int gid_i=gidList_[i];
          size_t numEntries = serialMatrix_->getNumEntriesInGlobalRow(gid_i);
          if ((int)numEntries > 2*maxRefNNZs_) {
            tmpCoeffs2.resize(numEntries);
            refIdxs2.resize(numEntries);
          }
          TpetraCrsMatrix::nonconst_global_inds_host_view_type refIdxs2Kokkos(refIdxs2.data(), refIdxs2.size());
          TpetraCrsMatrix::nonconst_values_host_view_type tmpCoeffs2Kokkos(tmpCoeffs2.data(), tmpCoeffs2.size());
          size_t tmpNNZs_s = 0;
          serialMatrix_->getGlobalRowCopy( gid_i, refIdxs2Kokkos, tmpCoeffs2Kokkos, tmpNNZs_s );
          tmpNNZs = (int)tmpNNZs_s;
          singleMatrix_[idx]->sumIntoGlobalValues( (GO)gid_i, Teuchos::ArrayView<const GO>(refIdxs2.data(), (size_t)tmpNNZs), Teuchos::ArrayView<const Scalar>(tmpCoeffs2.data(), (size_t)tmpNNZs) );
        }
      }

      // Wait for the other processors.
      tpetraMatrix_[0]->getComm()->barrier();
    }

  } // for ( int nB=0; nB<=M_; ++nB ) 

  return true;
}

//-----------------------------------------------------------------------------
// Function      : HBBlockJacobiPrecond::compute
// Purpose       : Compute a preconditioner M such that M ~= A^{-1}.
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 11/11/08
//-----------------------------------------------------------------------------
bool HBBlockJacobiPrecond::compute()
{
  bool precStatus = true;
  
  if (VERBOSE_LINEAR)
  {
    Xyce::dout() << "HBBlockJacobiPrecond::compute: " << std::endl;
  }

  // Compute numeric factorization for each block.
  for ( int i=0; i<endN_-beginN_; ++i ) {
    amesos2Ptr_[i]->numericFactorization();
  }

  // The preconditioner is a Tpetra::Operator that wraps the Amesos2 solvers.
  // It is created lazily on first apply() call if not already set.
  if ( Teuchos::is_null( tpetraPrec_ ) )
  {
    // Create the Tpetra operator that uses the Amesos2 solvers for block Jacobi.
    Teuchos::RCP<HBBlockJacobiTpetraOperator> tpetraOp = Teuchos::rcp( new HBBlockJacobiTpetraOperator );

    // N_ is already set from blockCount() in initGraph.
    // freqs_ has size 2*M_+1, and N_ = 2*M_+1 = freqs_.size().
    tpetraOp->initialize(
        amesos2Ptr_,
        hbLoaderPtr_,
        hbBuilderPtr_,
        freqs_,
        std::pair<int,int>(beginN_, endN_),
        (int)freqs_.size(),
        hbOsc_
        );

    tpetraPrec_ = tpetraOp;
  }

  if ( Teuchos::is_null( tpetraPrec_ ) )
    return false;

  return precStatus;
}

//-----------------------------------------------------------------------------
// Function      : HBBlockJacobiPrecond::apply
// Purpose       : Calls the actual preconditioner to apply y = M*x.
// Special Notes : Migrated from Epetra to Tpetra for Trilinos 17.x compatibility.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 11/11/08
//-----------------------------------------------------------------------------
int HBBlockJacobiPrecond::apply( MultiVector & x, MultiVector & y )
{
  int precStatus = 0;

  if (VERBOSE_LINEAR)
  {
    Xyce::dout() << "HBBlockJacobiPrecond::apply: " << std::endl;
  }

  // Cast the abstract vectors to TpetraVectorAccess to get Tpetra objects
  const TpetraVectorAccess* e_x = dynamic_cast<const TpetraVectorAccess*>( &x );
  TpetraVectorAccess* e_y = dynamic_cast<TpetraVectorAccess*>( &y );

  if (e_x && e_y) {
    // If there is no preconditioner to apply return a nonzero code
    if( Teuchos::is_null(tpetraPrec_) )
      precStatus = -1;
    else
      precStatus = tpetraPrec_->ApplyBlockJacobiMV(x, y);
  }
  else {
    Xyce::Report::DevelFatal0().in("HBBlockJacobiPrecond::apply()")
      << "Vectors are not TpetraVector instances!";
    precStatus = -1;
  }

  return precStatus;
}

} // namespace Linear
} // namespace Xyce
