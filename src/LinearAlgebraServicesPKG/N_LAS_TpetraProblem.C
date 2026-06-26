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
// Purpose        :
//
// Special Notes  :
//
// Creator        : Robert Hoekstra, SNL, Parallel Computational Sciences
//
// Creation Date  : 05/20/04
//
//
//
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>

// ---------- Standard Includes ----------

// ---------- Trilinos Includes ----------
#include <Tpetra_Operator.hpp>

// ----------   Xyce Includes   ----------

#include <N_LAS_TpetraProblem.h>

#include <N_LAS_Operator.h>
#include <N_LAS_TpetraMatrix.h>
#include <N_LAS_TpetraBlockMatrix.h>
#include <N_LAS_TpetraMultiVector.h>

#include <Teuchos_RCP.hpp>

namespace Xyce {
namespace Linear {

using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraOperator = Tpetra::Operator<Scalar, LO, GO, Node>;

//-----------------------------------------------------------------------------
// Function      : TpetraProblem::TpetraProblem
// Purpose       :
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL, Computational Sciences
// Creation Date : 05/20/04
// Modified      : Migrated from Epetra_LinearProblem to Tpetra::Operator
//-----------------------------------------------------------------------------
TpetraProblem::TpetraProblem( Matrix* A, MultiVector* x, MultiVector* b )
 : Problem(A,x,b),
   isOwned_(false)
{
  // Wrap the TpetraMatrix as a Tpetra::Operator for Amesos2/Belos.
  // TpetraMatrix doesn't inherit from Tpetra::Operator, so we need to
  // get the underlying Tpetra::CrsMatrix via tpetraObj().
  const TpetraMatrix* tpetraA = dynamic_cast<const TpetraMatrix*>(A);
  if (tpetraA) {
    // TpetraMatrix::tpetraObj() returns Tpetra::CrsMatrix& which inherits
    // (via RowMatrix) from Tpetra::Operator.
    const TpetraCrsMatrix& crsMat = tpetraA->tpetraObj();
    tpetraCrsMatrix_ = Teuchos::rcp(const_cast<TpetraCrsMatrix*>(&crsMat), false);
    tpetraOp_ = Teuchos::rcp(
        const_cast<TpetraOperator*>(
            static_cast<const TpetraOperator*>(&crsMat)),
        false);
  } else {
    // This path should not be reached for the Matrix* constructor
    std::cerr << "ERROR: TpetraProblem(Matrix*) - A is not TpetraMatrix!" << std::endl;
    tpetraOp_ = Teuchos::null;
    tpetraCrsMatrix_ = Teuchos::null;
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraProblem::TpetraProblem
// Purpose       :
// Special Notes :
// Scope         : Public
// Creator       : Todd Coffey, 1414
// Creation Date : 09/04/08
// Modified      : Migrated from Epetra_LinearProblem to Tpetra::Operator
//                 for Trilinos 17.x compatibility.
//                 Uses matrixFreeTpetraOperator() helper (to be created)
//                 instead of matrixFreeTpetraOperator().
//                 b_ and x_ are already created by the base Problem constructor.
TpetraProblem::TpetraProblem( Operator* Op, MultiVector* x, MultiVector* b )
 : Problem(Op,x,b),
   isOwned_(false)
{
  // Store the Tpetra::Operator for Amesos2/Belos.
  tpetraOp_ = Teuchos::rcp_dynamic_cast<TpetraOperator>(
      Teuchos::rcp(Op, false));
}

//-----------------------------------------------------------------------------
// Function      : TpetraProblem::TpetraProblem
// Purpose       :
// Special Notes : Constructor from an externally-provided Tpetra::Operator.
//                 This is the primary constructor for Trilinos 17.x solvers
//                 (Amesos2, Belos) that accept Tpetra::Operator directly.
// Scope         : Public
// Creator       : Migration from Epetra_LinearProblem
// Creation Date : Trilinos 17.x migration
//-----------------------------------------------------------------------------
TpetraProblem::TpetraProblem( const Teuchos::RCP<TpetraOperator>& tpetraOp )
 : Problem(),
   isOwned_(false),
   tpetraOp_(tpetraOp)
{
  // Empty constructor - the operator is provided externally.
  // Amesos2 and Belos accept Tpetra::Operator directly.
}

//-----------------------------------------------------------------------------
// Function      : TpetraProblem::~TpetraProblem
// Purpose       :
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/16/20
// Modified      : Migrated from Epetra_LinearProblem to Tpetra::Operator
//-----------------------------------------------------------------------------
TpetraProblem::~TpetraProblem()
{
  if (isOwned_)
  {
    delete A_;
    delete x_;
    delete b_;
  }
}

} // namespace Linear
} // namespace Xyce
