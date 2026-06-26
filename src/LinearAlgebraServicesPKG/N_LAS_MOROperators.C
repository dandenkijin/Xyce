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
// Purpose       : Implementation of the Tpetra::Operator interface to define
//                 inv(A)*B, where inv(A) is computed by Amesos.
// Special Notes :
//
// Creator       : Heidi Thornquist, SNL
//
// Creation Date : 06/04/12
//
//
//
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>


// ---------- Standard Includes ----------

#include <algorithm>

// ----------   Xyce Includes   ----------

#include <N_ERH_ErrorMgr.h>
#include <N_LAS_MOROperators.h>
#include <N_LAS_Problem.h>

#include <N_LAS_TpetraProblem.h>
#include <N_LAS_TpetraMatrix.h>
#include <N_LAS_TpetraMultiVector.h>
#include <N_PDS_TpetraParMap.h>

// ----------  Other Includes   ----------

#include <BelosLinearProblem.hpp>
#include <BelosBlockGmresIter.hpp>
#include <BelosDGKSOrthoManager.hpp>
#include <BelosStatusTestMaxIters.hpp>
#include <BelosOutputManager.hpp>
#include <BelosTpetraAdapter.hpp>

#include <Tpetra_MultiVector.hpp>
#include <Tpetra_Operator.hpp>

namespace Xyce {
namespace Linear {

//-----------------------------------------------------------------------------
// Function      : MORGenOp::MORGenOp
// Purpose       : Constructor
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/04/12
//-----------------------------------------------------------------------------
MORGenOp::MORGenOp( const Teuchos::RCP<Linear::Solver>& solver,
                    const Teuchos::RCP<Linear::Matrix>& B,
                    bool reuseFactors, bool useTranspose )
  : reuseFactors_(reuseFactors),
    useTranspose_(useTranspose),
    solver_(solver)
{
  Linear::Matrix& lasMatrix = const_cast<Linear::Matrix&>( *B );
  B_ = Teuchos::rcp_dynamic_cast<TpetraOperator>(
    Teuchos::rcpFromRef(dynamic_cast<TpetraMatrix&>(lasMatrix).tpetraObj()));

  Linear::Problem& lasProblem = const_cast<Linear::Problem&>( solver->getProblem() );
  problem_ = Teuchos::rcp_dynamic_cast<TpetraProblem>(Teuchos::rcpFromRef(lasProblem));

  // Tpetra::Operator does not support useTranspose()/setUseTranspose()
  // The transpose state is managed via the apply() mode parameter
}

//-----------------------------------------------------------------------------
// Function      : MORGenOp::Apply()
// Purpose       : Applies the operator inv(A)*B*X = Y
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/04/12
//-----------------------------------------------------------------------------
void MORGenOp::apply(const TpetraMultiVector& X, TpetraMultiVector& Y,
                       Teuchos::ETransp mode, Scalar alpha, Scalar beta) const
{
  // Get Tpetra vectors from the problem — used in both modes
  TpetraMultiVector* tpetraRHS = &dynamic_cast<TpetraMultiVecImpl*>(problem_->getRHS())->tpetraObj();
  TpetraMultiVector* tpetraLHS = &dynamic_cast<TpetraMultiVecImpl*>(problem_->getLHS())->tpetraObj();

  if (mode == Teuchos::NO_TRANS) {

    // Storage for B*X
    TpetraMultiVector BX(X.getMap(),X.getNumVectors());

    // Apply B*X
    B_->apply(X, BX, Teuchos::NO_TRANS, 1.0, 0.0);
    Y.putScalar(0.0);

    // Solve the linear system A*Y = BX
    // Copy BX into the problem's RHS and zero the LHS
    tpetraRHS->update(1.0, BX, 0.0);
    tpetraLHS->putScalar(0.0);

    solver_->solve( reuseFactors_ );

    // Copy the solution from the problem's LHS into Y
    Y.update(1.0, *tpetraLHS, 0.0);
  }
  else {
    // Storage for A^{-T}*X
    TpetraMultiVector ATX(X.getMap(),X.getNumVectors());
    TpetraMultiVector tmpX = X;

    // Solve the linear system A^T*ATX = X
    tpetraRHS->update(1.0, tmpX, 0.0);
    tpetraLHS->putScalar(0.0);

    solver_->solveTranspose( reuseFactors_ );

    // Apply B*ATX
    B_->apply(ATX, Y, Teuchos::NO_TRANS, 1.0, 0.0);
  }
}

// Generate basis vectors for K(inv(G + s0*C)*C, R), where Op = inv(G + s0*C)*C
Teuchos::RCP<const Linear::MultiVector> createKrylovBasis( const Teuchos::RCP<Linear::MORGenOp>& Op,
                                                           const Teuchos::RCP<Linear::MultiVector>& R,
                                                           int numBlocks, int blockSize )
{
  // ---------------------------------------------------------------------
  // Now use Belos to compute the basis vectors for K_k(inv(G + s0*C)*C, R)
  // ---------------------------------------------------------------------

  // Helpful typedefs for the templates
  typedef double                            ST;
  typedef TpetraMultiVector                 MV;
  typedef TpetraOperator                    OP;
  typedef Belos::MultiVecTraits<ST,MV>      MVT;

  // Output manager.
  Belos::OutputManager<ST> printer;

  // Status test.
  Belos::StatusTestMaxIters<ST, MV, OP> maxIterTest( numBlocks );

  // Orthogonalization manager.
  Belos::DGKSOrthoManager<ST, MV, OP> orthoMgr;

  // Linear Problem.

  // Reuse R.  We need the basis vectors for K(inv(G + s0*C)*C, R)
  Teuchos::RCP<TpetraMultiVecImpl> EMV = Teuchos::rcp_dynamic_cast<TpetraMultiVecImpl>( R );
  TpetraMultiVecImpl temp( *(R->pmap()), blockSize );
  Belos::LinearProblem<ST, MV, OP > problem( Op,
                                             Teuchos::rcp( &temp.tpetraObj(), false ),
                                             Teuchos::rcp( &EMV->tpetraObj(), false ));
  problem.setProblem();

  // Create parameter list.
  Teuchos::ParameterList params;
  params.set("Num Blocks", numBlocks);
  params.set("Block Size", blockSize);

  // Create Krylov subspace iteration from Belos
  Belos::BlockGmresIter<ST, MV, OP> krylovIter( Teuchos::rcp( &problem, false ),
                                                Teuchos::rcp( &printer, false ),
                                                Teuchos::rcp( &maxIterTest, false ),
                                                Teuchos::rcp( &orthoMgr, false ),
                                                params );

  // Get a matrix to hold the orthonormalization coefficients.
  Teuchos::RCP<Teuchos::SerialDenseMatrix<int,ST> > z
    = Teuchos::rcp( new Teuchos::SerialDenseMatrix<int,ST>( blockSize, blockSize) );

  // Orthonormalize the Krylov kernel vectors V
  Teuchos::RCP<MV> V = Teuchos::rcp( new TpetraMultiVector( EMV->tpetraObj() ) );
  orthoMgr.normalize( *V, z );

  // Set the new state and initialize the solver to use R as the kernel vectors.
  Belos::GmresIterationState<ST,MV> initState;
  initState.V = V;
  initState.z = z;
  initState.curDim = 0;
  krylovIter.initializeGmres(initState);

  // Have the solver iterate until the basis size is computed
  try {
    krylovIter.iterate();
  }
  catch (const Belos::GmresIterationOrthoFailure &e) {
    // This might happen if the basis size is the same as the operator's dimension.
  }
  catch (const std::exception &e) {
    return Teuchos::null;
  }

  // Get the basis vectors back from the iteration object
  Belos::GmresIterationState<ST,MV> newState = krylovIter.getState();

  // Return a copy of the Krylov vectors
  TpetraMultiVector* copyV = new TpetraMultiVector( *(newState.V) );
  Teuchos::RCP<const Linear::MultiVector> retV =
    Teuchos::rcp( new TpetraMultiVecImpl( copyV, true ) );

  return retV;
}

Linear::MultiVector* cloneView( Linear::MultiVector* V, int k )
{
  // Cast to a Tpetra-aware object
  TpetraMultiVecImpl* EMV = dynamic_cast<TpetraMultiVecImpl*>( V );

  // Create a new multivector with k columns from the same map
  TpetraMultiVecImpl* newV = new TpetraMultiVecImpl(
    new TpetraMultiVector( EMV->tpetraObj().getMap(), (size_t)k ), true );

  return newV;
}

const Linear::MultiVector* cloneView( const Linear::MultiVector* V, int k )
{
  // Cast to a Tpetra-aware object
  const TpetraMultiVecImpl* EMV = dynamic_cast<const TpetraMultiVecImpl*>( V );

  // Create a new multivector with k columns
  const TpetraMultiVecImpl* newV = new TpetraMultiVecImpl(
    new TpetraMultiVector( EMV->tpetraObj().getMap(), k ), true );

  return newV;
}

Linear::MultiVector* transferSDMtoMV( Parallel::ParMap& sdm_map, Teuchos::SerialDenseMatrix<int, double>& sdm )
{
  // Create a multivector with the SerialDenseMatrix and ParMap
  Parallel::TpetraParMap& t_mapPtr = dynamic_cast<Parallel::TpetraParMap&>( sdm_map );

  Teuchos::RCP<const TpetraMap> tpetraMap = t_mapPtr.tpetraMap();
  int numCols = sdm.numCols();
  TpetraMultiVector* new_eMV = new TpetraMultiVector(tpetraMap, numCols);
  // Copy data from SerialDenseMatrix into the multivector
  for (int col = 0; col < numCols; ++col) {
    Teuchos::ArrayRCP<Scalar> colView = new_eMV->getDataNonConst(col);
    for (int row = 0; row < sdm.stride(); ++row) {
      colView[row] = sdm(row, col);
    }
  }
  TpetraMultiVecImpl* newMV = new TpetraMultiVecImpl( new_eMV, true );

  return newMV;
}

// Perform V'*W
void blockDotProduct( const Linear::MultiVector& V, const Linear::MultiVector& W,
                      Teuchos::SerialDenseMatrix<int,double>& result )
{
  const TpetraMultiVecImpl& eV = dynamic_cast<const TpetraMultiVecImpl&>(V);
  const TpetraMultiVecImpl& eW = dynamic_cast<const TpetraMultiVecImpl&>(W);

  // Helpful typedefs for the templates
  typedef double                            ST;
  typedef TpetraMultiVector                 MV;
  typedef Belos::MultiVecTraits<ST,MV>      MVT;

  MVT::MvTransMv( 1.0, eV.tpetraObj(), eW.tpetraObj(), result );
}

} // namespace Linear
} // namespace Xyce
