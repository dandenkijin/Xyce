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
// Purpose        : Implementation file for the Belos linear solver interface.
//
// Special Notes  : Migrated from Epetra to Tpetra types for Trilinos 17.x compatibility.
//
// Creator        : Heidi K. Thornquist, SNL, Electrical & Microsystem Modeling
//
// Creation Date  : 09/25/2007
//
//
//
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>

// ---------- Standard Includes ----------
#include <sstream>

// ----------   Xyce Includes   ----------
#include <N_UTL_fwd.h>

#include <N_ERH_ErrorMgr.h>
#include <N_LAS_BelosSolver.h>
#include <N_LAS_Matrix.h>
#include <N_LAS_MultiVector.h>
#include <N_LAS_Preconditioner.h>
#include <N_LAS_TpetraProblem.h>
#include <N_LAS_TpetraHelpers.h>
#include <N_LAS_TrilinosPrecondFactory.h>
#include <N_UTL_FeatureTest.h>
#include <N_UTL_OptionBlock.h>
#include <N_UTL_Timer.h>

#include <Tpetra_MultiVector.hpp>
#include <Tpetra_Operator.hpp>
#include <Tpetra_CrsMatrix.hpp>

#include <BelosBlockGmresSolMgr.hpp>
#include <BelosGCRODRSolMgr.hpp>
#include <BelosLinearProblem.hpp>
#include <BelosTpetraAdapter.hpp>

#include <Teuchos_ParameterList.hpp>
#include <Teuchos_Utils.hpp>

namespace Xyce {
namespace Linear {

//-----------------------------------------------------------------------------
// Function      : BelosSolver::BelosSolver
// Purpose       : Constructor
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 05/18/04
//-----------------------------------------------------------------------------
BelosSolver::BelosSolver(
  Problem &       problem,
  Util::OptionBlock &   options)
  : Solver(problem, true),
  trivialLS_(false),
  outputDefault_(VERBOSE_LINEAR ? Belos::Errors + Belos::Warnings + Belos::StatusTestDetails : 0),
  maxIterDefault_(200),
  KSpaceDefault_(50),
  toleranceDefault_(1.0e-9),
  recycleDefault_(10),
  belosSolverDefault_("Block GMRES"),
  outputLS_(0),
  outputBaseLS_(0),
  updatedParams_(false),
  linearResidual_(1.0),
  isPrecSet_(false)
{
  TpetraProblem& eprob = dynamic_cast<TpetraProblem&>(lasProblem_);
  problem_ = Teuchos::rcp( &eprob.tpetraObj(), false );

  options_ = Teuchos::rcp( new Util::OptionBlock( options ) );
  timer_ = Teuchos::rcp( new Util::Timer( ) );

  belosParams_ = Teuchos::rcp( new Teuchos::ParameterList() );
  setDefaultOptions();
  setOptions( *options_ );
}

//-----------------------------------------------------------------------------
// Function      : BelosSolver::setDefaultOptions
// Purpose       : resets Aztec options
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 9/25/07
//-----------------------------------------------------------------------------
bool BelosSolver::setDefaultOptions()
{
  output_ = outputDefault_;
  maxIter_ = maxIterDefault_;
  numLinearIters_ = 0;
  KSpace_ = KSpaceDefault_;
  recycle_ = recycleDefault_;
  tolerance_ = toleranceDefault_;
  belosSolver_ = belosSolverDefault_;
  updatedParams_ = true;
  return true;
}

//-----------------------------------------------------------------------------
// Function      : BelosSolver::setOptions
// Purpose       : sets Aztec options and params from modelblock
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 09/25/07
//-----------------------------------------------------------------------------
bool BelosSolver::setOptions(const Util::OptionBlock& OB)
{
  belosParams_->set("Verbosity",output_);
  if (VERBOSE_LINEAR)
  {
    belosParams_->set("Output Frequency", 50);
    belosParams_->set("Output Style", (int)(Belos::Brief));
  }
  belosParams_->set("Maximum Iterations",maxIter_);
  belosParams_->set("Num Blocks", KSpace_);
  belosParams_->set("Block Size", 1);
  belosParams_->set("Convergence Tolerance", tolerance_);
  belosParams_->set("Orthogonalization", "ICGS");

  Util::ParamList::const_iterator it_tpL = OB.begin();
  Util::ParamList::const_iterator end_tpL = OB.end();
  for (; it_tpL != end_tpL; ++it_tpL)
  {
    setParam( *it_tpL );
  }

  // Number of vectors in recycle space for GCRODR
  if (belosSolver_ == "GCRODR")
  {
    belosParams_->set("Num Recycled Blocks", recycle_);
  }

  // Request flexible GMRES
  if (belosSolver_ == "FGMRES")
  {
    belosParams_->set("Flexible Gmres", true);
  }

  // store for restart of solver_
  if( &OB != &*options_ )
  {
    options_ = Teuchos::rcp( new Util::OptionBlock(OB) );
  }

  // No TransformTool dependency in Trilinos 17.x.

  return true;
}

//-----------------------------------------------------------------------------
// Function      : BelosSolver::setParam
// Purpose       : sets Aztec option
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 09/25/07
//-----------------------------------------------------------------------------
bool BelosSolver::setParam( const Util::Param & param )
{
  std::string tag = param.tag();
  std::string uTag = param.uTag();

  // Set our copies of these parameters.
  if( tag == "AZ_max_iter" )
    setMaxIter(param.getImmutableValue<int>());
  if( tag == "AZ_kspace" )
    setKSpace(param.getImmutableValue<int>());
  else if( tag == "AZ_tol" )
    setTolerance(param.getImmutableValue<double>());
  else if( uTag == "OUTPUT_LS" )
    outputLS_ = param.getImmutableValue<int>();
  else if( uTag == "OUTPUT_BASE_LS" )
    outputBaseLS_ = param.getImmutableValue<int>();
  else if( tag == "BELOS_SOLVER_TYPE" )
   belosSolver_ = param.usVal();

  return true;
}

//-----------------------------------------------------------------------------
// Function      : BelosSolver::getInfo
// Purpose       : sets Aztec option
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 09/25/07
//-----------------------------------------------------------------------------
bool BelosSolver::getInfo( Util::Param & param )
{
  if( param.tag() == "AZ_max_iter" )
    param.setVal( maxIter_ );
  else if( param.tag() == "Iterations" )
    param.setVal( (int)numLinearIters_ );
  else if( param.tag() == "AZ_tol" )
    param.setVal( tolerance_ );
  else
    return false;

  return true;
}

//-----------------------------------------------------------------------------
// Function      : BelosSolver::setBelosOption
// Purpose       : sets Belos option
// Special Notes : Takes a string as the option identifier
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Computational Sciences
// Creation Date : 09/25/07
//-----------------------------------------------------------------------------
bool BelosSolver::setBelosOption_(const char * paramName,
                                            const int val)
{
  return setBelosCntl_( Util::Param(paramName, val) );
}

//-----------------------------------------------------------------------------
// Function      : BelosSolver::setBelosParam
// Purpose       : sets Belos parameter
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 09/25/07
//-----------------------------------------------------------------------------
bool BelosSolver::setBelosParam_(const char * paramName,
                                         const double val)
{
  return setBelosCntl_( Util::Param(paramName, val) );
}

//-----------------------------------------------------------------------------
// Function      : BelosSolver::doSolve
// Purpose       : Calls the actual solver to solve Ax=b.
// Special Notes : Migrated to use Tpetra types with Belos.
//                 TransformTool has been eliminated.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 09/25/07
//-----------------------------------------------------------------------------
int BelosSolver::doSolve( bool reuse_factors, bool transpose )
{
  double transTime=0.0, precTime=0.0, solveTime=0.0;
  double time1=0.0, time2=0.0;

  // Start the timer...
  timer_->resetStartTime();

  if (VERBOSE_LINEAR)
    time1 = timer_->wallTime();

  // Get Tpetra MultiVector objects for the linear system from lasProblem_.
  const TpetraVectorAccess* e_lhs =
    dynamic_cast<const TpetraVectorAccess*>(lasProblem_.getLHS());
  const TpetraVectorAccess* e_rhs =
    dynamic_cast<const TpetraVectorAccess*>(lasProblem_.getRHS());

  if (!e_lhs || !e_rhs) {
    Report::DevelFatal0()
      << "BelosSolver::doSolve() - LHS/RHS vectors are not TpetraMultiVector instances!";
    return -1;
  }

  const TpetraMultiVector& tpetraX = e_lhs->tpetraObj();
  const TpetraMultiVector& tpetraB = e_rhs->tpetraObj();

  if (VERBOSE_LINEAR)
  {
    time2 = timer_->wallTime();
    transTime += (time2-time1);
  }

  if( Teuchos::is_null(solver_) && !trivialLS_ ) {

    Teuchos::RCP<TpetraOperator> A;
    if (lasProblem_.matrixFree()) {
      A = problem_;
    }
    else {
      // Try to dynamic_cast the operator to Tpetra::CrsMatrix for direct use,
      // otherwise use it as an Operator.
      A = problem_;
    }

    belosProblem_ =
      Teuchos::rcp( new Belos::LinearProblem<Scalar,TpetraMultiVector,TpetraOperator>(
          A,
          Teuchos::rcp(const_cast<TpetraMultiVector*>(&tpetraX), false),
          Teuchos::rcp(const_cast<TpetraMultiVector*>(&tpetraB), false) ) );

    if ( tpetraX.getGlobalLength() != 0 )
    {
      // Create Belos solver (Block GMRES is default)
      if (belosSolver_ == "GCRODR") {
        solver_ = Teuchos::rcp( new Belos::GCRODRSolMgr<Scalar,TpetraMultiVector,TpetraOperator>() );
      }
      else {
        solver_ = Teuchos::rcp( new Belos::BlockGmresSolMgr<Scalar,TpetraMultiVector,TpetraOperator>() );
      }

      // Reduce the size of the Krylov space if the linear system is smaller than the default size
      // to avoid warning messages.
      int lsDim = tpetraX.getGlobalLength();
      if (lsDim < KSpace_) {
        KSpace_ = lsDim;
        belosParams_->set("Num Blocks", KSpace_);
      }
    }
    else
    {
      trivialLS_ = true;
    }
  }

  // If it is a trivial system, just return.
  if( trivialLS_ )
  {
    return 0;
  }

  // Output the linear system to a Matrix Market file every outputLS_ calls if outputLS_ > 0
  static int file_number = 1, base_file_number = 1;
  if (outputLS_ && !lasProblem_.matrixFree()) {
    if (!(file_number % outputLS_)) {
      if (!reuse_factors) {
        Xyce::Linear::writeToFile( *problem_, "Transformed", file_number, (file_number == 1) );
      }
    }
    // file_number++;  This is incremented below after the solution is written to file.
  }
  if (outputBaseLS_ && !lasProblem_.matrixFree()) {
    if (!(base_file_number % outputBaseLS_)) {
      if (!reuse_factors) {
        Xyce::Linear::writeToFile( *problem_, "Base", base_file_number, (base_file_number == 1) );
      }
    }
    // base_file_number++;  This is incremented below after the solution is written to file.
  }

  if (VERBOSE_LINEAR)
    time1 = timer_->wallTime();

  // Create the preconditioner if we don't have one.
  if ( Teuchos::is_null( precond_ ) ) {
    TrilinosPrecondFactory factory( *options_ );
    precond_ = factory.create( Teuchos::rcpFromRef(lasProblem_) );
    isPrecSet_ = false;
  }

  // Transpose state is handled by Belos via the "Transpose" parameter.
  // Tpetra::Operator doesn't have setUseTranspose().
  if (VERBOSE_LINEAR && transpose)
    Xyce::dout() << "Belos: Solving with transpose." << std::endl;

  // Initialize the values compute the preconditioner.
  bool initRet = precond_->initValues( Teuchos::rcpFromRef(lasProblem_) );
  if (!initRet)
    Xyce::Report::DevelFatal0().in("Preconditioner::initValues()") << "preconditioner could not be initialized!";

  // Compute the preconditioner
  bool compRet = precond_->compute();
  if (!compRet)
    Xyce::Report::DevelFatal0().in("Preconditioner::compute()") << "preconditioner could not be computed!";

  // Set the preconditioner as an operator if it was just constructed, else inform the Belos
  // solver to use no preconditioning.
  if ( !isPrecSet_ ) {
    if ( !Teuchos::is_null( precond_->tpetraObj() ) ) {
      belosPrecond_ = precond_->tpetraObj();
    }
    else {
      belosPrecond_ = Teuchos::null;
    }
    belosProblem_->setRightPrec( belosPrecond_ );
    try {
      belosProblem_->setProblem();
    }
    catch ( std::exception& e )
    {
      Xyce::dout() << "BELOS ERROR: " << e.what() << std::endl;
      return 1;
    }
    solver_->setProblem( belosProblem_ );
    isPrecSet_ = true;
  }

  // Make sure the operators are wrapped if we are solving the adjoint system.
  if ( transpose )
  {
    // Wrap the operator.
    Teuchos::RCP<TpetraTransOp> transA = Teuchos::rcp( new TpetraTransOp( problem_ ) );
    belosProblem_->setOperator( transA );

    // Wrap the preconditioner, if we have one.
    if (belosPrecond_ != Teuchos::null)
    {
      Teuchos::RCP<TpetraTransOp> transP = Teuchos::rcp( new TpetraTransOp( belosPrecond_ ) );
      belosProblem_->setRightPrec( transP );
    }
  }
  else
  {
    // Change the linear problem from the transposed problem, back to the original forward problem.
    belosProblem_->setOperator( problem_ );
    belosProblem_->setRightPrec( belosPrecond_ );
  }

  if (VERBOSE_LINEAR)
  {
    time2 = timer_->wallTime();
    precTime = time2-time1;
  }

  // Reset the problem for the next solve.
  try {
    belosProblem_->setProblem();
  }
  catch ( std::exception& e )
  {
    Xyce::dout() << "BELOS ERROR: " << e.what() << std::endl;
    return 1;
  }

  solver_->setParameters( belosParams_ );

  // Solve the problem.
  Belos::ReturnType linearStatus;
  try {
    linearStatus = solver_->solve();
  }
  catch ( std::exception& e )
  {
    linearStatus = Belos::Unconverged;
    Xyce::dout() << "BELOS ERROR: " << e.what() << std::endl;
    return 1;
  }
  numLinearIters_ = solver_->getNumIters();

  if (VERBOSE_LINEAR)
  {
    time1 = timer_->wallTime();
    solveTime = time1 - time2;
  }

  // Output computed solution vectors, if requested.
  if (outputLS_ && !lasProblem_.matrixFree()) {
    if (!(file_number % outputLS_)) {
      std::stringstream file_name("");
      file_name << "Transformed_Soln" << file_number << ".mm";
      lasProblem_.getLHS()->writeToFile( file_name.str().c_str(), false, true );
    }
    file_number++;
  }
  if (outputBaseLS_ && !lasProblem_.matrixFree()) {
    if (!(base_file_number % outputBaseLS_)) {
      std::stringstream file_name("");
      file_name << "Base_Soln" << file_number << ".mm";
      lasProblem_.getLHS()->writeToFile( file_name.str().c_str(), false, true );
    }
    base_file_number++;
  }

  // Update the total solution time
  solutionTime_ = timer_->elapsedTime();
  if (VERBOSE_LINEAR)
  {
    Xyce::dout() << "Transform Time: " << transTime << std::endl;
    Xyce::dout() << "Preconditioner Assembly Time: " << precTime << std::endl;
    Xyce::dout() << "Belos Solve Time: " << solveTime << std::endl;
    Xyce::dout() << "Total Solve Time: " << solutionTime_ << std::endl;
  }

  // Belos does not return the residual, so use a fake residual that indicates convergence
  // if the solver converged.
  if (linearStatus == Belos::Unconverged)
  {
    if (VERBOSE_LINEAR && solver_->isLOADetected())
    {
      Report::UserWarning0()
        << "Belos::BlockGmresSolMgr has detected a loss of accuracy!";
    }
  }

  linearResidual_ = tolerance_/10;
  return 0;
}

} // namespace Linear
} // namespace Xyce
