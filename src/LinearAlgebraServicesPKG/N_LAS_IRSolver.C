//-----------------------------------------------------------------------------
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
//-----------------------------------------------------------------------------

#include <Xyce_config.h>
#include <N_LAS_IRSolver.h>
#include <N_ERH_ErrorMgr.h>

// TEMPORARY STUB: IRSolver is disabled for Trilinos 17.x migration.
// The iterative refinement logic uses TpetraProblem by value (not pointer),
// references the removed Transform class, and calls solve() with
// Xyce::MultiVector* instead of Tpetra::MultiVector*.
// This requires a deep rewrite of the iterative refinement logic.

namespace Xyce {
namespace Linear {

IRSolver::IRSolver(Problem & prob, Util::OptionBlock &)
: Solver(prob, false), type_("KLU2"), ir_min_tol_(1e-2), ir_tol_(1e-9),
  repivot_(true), outputLS_(0), outputBaseLS_(0), outputFailedLS_(0),
  nIter_(0), options_(0), timer_(0)
{
  Report::UserFatal0() << "IRSolver is not available with Trilinos 17.x";
}

IRSolver::~IRSolver() {}

bool IRSolver::setOptions(const Util::OptionBlock &) { return true; }
bool IRSolver::setDefaultOptions() { return true; }
bool IRSolver::setParam(const Util::Param &) { return true; }
bool IRSolver::getInfo(Util::Param &) { return true; }

int IRSolver::doSolve(bool, bool) {
  Report::UserFatal0() << "IRSolver::doSolve() not available with Trilinos 17.x";
  return -1;
}

} // namespace Linear
} // namespace Xyce
