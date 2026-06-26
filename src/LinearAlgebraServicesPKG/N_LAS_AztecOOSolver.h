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
// Purpose        : AztecOO Interface (STUB)
//
// Special Notes  : AztecOO was removed in Trilinos 17.x. This class is
//                  retained as a stub that reports an error and returns -1.
//                  Use Belos (N_LAS_BelosSolver) instead.
//
// Creator        : Robert Hoekstra, SNL, Parallel Computational Sciences
//
// Creation Date  : 05/18/04
//
//
//
//
//-----------------------------------------------------------------------------

#ifndef Xyce_N_LAS_AztecOOSolver_h
#define Xyce_N_LAS_AztecOOSolver_h

#include <Teuchos_RCP.hpp>
#include <N_LAS_fwd.h>
#include <N_UTL_fwd.h>

#include <N_LAS_Solver.h>

#include <N_UTL_Param.h>

namespace Xyce {
namespace Linear {

//-----------------------------------------------------------------------------
// Class         : AztecOOSolver
// Purpose       : Stub for removed AztecOO iterative solver.
//                 Reports error and returns -1 for all solves.
// Special Notes : AztecOO was removed in Trilinos 17.x.
//                 Use Belos (N_LAS_BelosSolver) instead.
// Creator       : Robert Hoekstra, SNL, Parallel Compuational Sciences
// Creation Date : 05/18/04
//-----------------------------------------------------------------------------
class AztecOOSolver : public Solver
{

public:

  //Constructors
  AztecOOSolver(
    Problem &     problem,
    Util::OptionBlock & options);

  // Destructor
  ~AztecOOSolver();

  //Control of solver options (stubs)
  bool setOptions( const Util::OptionBlock & OB );
  bool setDefaultOptions();
  bool setParam( const Util::Param & param );
  bool setPreconditioner( const Teuchos::RCP<Preconditioner>& precond )
  { return true; }

  //Retrieve of solver information (stubs)
  bool getInfo( Util::Param & info );

  //Actual Solve Call - always returns -1
  int doSolve( bool reuse_factors, bool transpose = false );

  //Residual Value
  double residual() { return linearResidual_; }

private:

  // Linear residual returned from the linear solver
  double linearResidual_;
  // Number of linear iterations returned from the linear solver
  unsigned int numLinearIters_;

  //Output linear system every outputLS_ calls
  int outputLS_;
  int outputBaseLS_;

  // Option block pointer
  Util::OptionBlock * options_;

  // Timing tool
  Util::Timer * timer_;
};

} // namespace Linear
} // namespace Xyce

#endif // Xyce_N_LAS_AztecOOSolver_h
