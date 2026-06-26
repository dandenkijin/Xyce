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
//                  interface (STUB).
//
// Special Notes  : AztecOO was removed in Trilinos 17.x. This file is
//                  a stub that reports an error and returns -1.
//                  Use Belos (N_LAS_BelosSolver) instead.
//
// Creator        : Scott A. Hutchinson, SNL, Parallel Computational Sciences
//
// Creation Date  : 05/20/00
//
//
//
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>

// ---------- Standard Includes ----------
#include <sstream>

// ----------   Xyce Includes   ----------
#include <N_LAS_AztecOOSolver.h>

#include <N_UTL_fwd.h>

#include <N_ERH_ErrorMgr.h>
#include <N_LAS_Matrix.h>
#include <N_LAS_MultiVector.h>
#include <N_LAS_Problem.h>
#include <N_LAS_Preconditioner.h>
#include <N_UTL_OptionBlock.h>
#include <N_UTL_Timer.h>

namespace Xyce {
namespace Linear {

//-----------------------------------------------------------------------------
// Function      : AztecOOSolver::AztecOOSolver
// Purpose       : Constructor (stub)
// Special Notes :
// Scope         : Public
// Creator       : Robert J. Hoekstra, SNL, Parallel Computational Sciences
// Creation Date : 05/18/04
//-----------------------------------------------------------------------------
AztecOOSolver::AztecOOSolver(
  Problem &       problem,
  Util::OptionBlock &   options)
  : Solver(problem, true),
  linearResidual_(1.0),
  numLinearIters_(0),
  outputLS_(0),
  outputBaseLS_(0),
  options_( new Util::OptionBlock( options ) ),
  timer_( new Util::Timer())
{
  setOptions( options );
}

//-----------------------------------------------------------------------------
// Function      : AztecOOSolver::~AztecOOSolver
// Purpose       : Destructor (stub)
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL, Parallel Computational Sciences
// Creation Date : 05/18/04
//-----------------------------------------------------------------------------
AztecOOSolver::~AztecOOSolver()
{
  delete options_;
  delete timer_;
}

//-----------------------------------------------------------------------------
// Function      : AztecOOSolver::setDefaultOptions
// Purpose       : Set defaults (stub - no-op)
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL, Parallel Computational Sciences
// Creation Date : 5/18/04
//-----------------------------------------------------------------------------
bool AztecOOSolver::setDefaultOptions()
{
  return true;
}

//-----------------------------------------------------------------------------
// Function      : AztecOOSolver::setOptions
// Purpose       : Set options (stub - stores options block)
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL, Parallel Computational Sciences
// Creation Date : 05/18/04
//-----------------------------------------------------------------------------
bool AztecOOSolver::setOptions(const Util::OptionBlock & OB)
{
  if( options_ ) delete options_;
  options_ = new Util::OptionBlock(OB);
  return true;
}

//-----------------------------------------------------------------------------
// Function      : AztecOOSolver::setParam
// Purpose       : Set parameter (stub - no-op)
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL, Parallel Computational Sciences
// Creation Date : 05/18/04
//-----------------------------------------------------------------------------
bool AztecOOSolver::setParam( const Util::Param & param )
{
  return true;
}

//-----------------------------------------------------------------------------
// Function      : AztecOOSolver::getInfo
// Purpose       : Get info (stub - no-op)
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL, Parallel Computational Sciences
// Creation Date : 05/18/04
//-----------------------------------------------------------------------------
bool AztecOOSolver::getInfo( Util::Param & param )
{
  return true;
}

//-----------------------------------------------------------------------------
// Function      : AztecOOSolver::doSolve
// Purpose       : Solve (stub - reports error and returns -1)
// Special Notes : AztecOO was removed in Trilinos 17.x.
//                 Use Belos (N_LAS_BelosSolver) instead.
// Scope         : Public
// Creator       : Robert J. Hoekstra, SNL, Parallel Computational Sciences
// Creation Date : 05/18/04
//-----------------------------------------------------------------------------
int AztecOOSolver::doSolve( bool reuse_factors, bool transpose )
{
  // Report error - AztecOO is not available in Trilinos 17.x
  Report::UserError0()
    << "AztecOO solver is not available in Trilinos 17.x. "
    << "Please use Belos (N_LAS_BelosSolver) instead.";

  // Put zeros in the solution
  lasProblem_.getLHS()->putScalar( 0.0 );

  return -1;
}

} // namespace Linear
} // namespace Xyce
