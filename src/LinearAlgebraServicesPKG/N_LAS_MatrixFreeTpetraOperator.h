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
// Purpose        : This is an HB specific class that derives off of
// Tpetra::Operator and supports the matrix-free load method that we need for
// HB.  It takes a pointer to an operator so that it can correctly do
// the apply function, which calls applyJacobian in the nonlinear solver.
//
// Creator        : Todd Coffey, 1414
//
// Creation Date  : 09/04/08
//
//
//
//
//-------------------------------------------------------------------------

#ifndef Xyce_N_LAS_MatrixFreeTpetraOperator_h
#define Xyce_N_LAS_MatrixFreeTpetraOperator_h

// ---------- Standard Includes ----------
#include <Kokkos_Core.hpp>
#include <Tpetra_KokkosCompat_ClassicNodeAPI_Wrapper.hpp>
#include <Teuchos_RCP.hpp>

// ---------- Trilinos Includes ----------

#include <Tpetra_Operator.hpp>
#include <Tpetra_MultiVector.hpp>

// ----------   Xyce Includes   ----------

#include <N_LAS_MultiVector.h>
#include <N_LAS_Operator.h>
#include <N_PDS_TpetraParMap.h>

// ---------- Using Declarations ------------
using Teuchos::RCP;
using Teuchos::rcp;

namespace Xyce {
namespace Linear {

// Tpetra type traits for Xyce
using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraMultiVector = Tpetra::MultiVector<Scalar,LO,GO,Node>;
using TpetraMap = Tpetra::Map<LO,GO,Node>;

//-----------------------------------------------------------------------------
// Class         : MatrixFreeTpetraOperator
// Purpose       : Matrix Free Tpetra Operator concrete class
// Special Notes :
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------

class MatrixFreeTpetraOperator : virtual public Xyce::Linear::Operator, virtual public Tpetra::Operator<Scalar,LO,GO,Node>
{

public:

  MatrixFreeTpetraOperator();

  virtual ~MatrixFreeTpetraOperator();

  void initialize(
      RCP<Xyce::Linear::Operator> linearOperator,
      RCP<const Parallel::ParMap> solutionMap
      );

    //! If set true, transpose of this operator will be applied.
  int SetUseTranspose(bool UseTranspose);

    //! Returns the result of a Tpetra::Operator applied to a Tpetra::MultiVector X in Y.
  int Apply(const TpetraMultiVector& X, TpetraMultiVector& Y) const;
  int Apply(const Linear::MultiVector& X, Linear::MultiVector& Y) const;

  // Override Tpetra::Operator::apply (lowercase) to make class concrete.
  // Tpetra::Operator::apply returns void and has additional mode/alpha/beta params.
  void apply(const TpetraMultiVector& X, TpetraMultiVector& Y,
             Teuchos::ETransp mode = Teuchos::NO_TRANS,
             Scalar alpha = Teuchos::ScalarTraits<Scalar>::one(),
             Scalar beta = Teuchos::ScalarTraits<Scalar>::zero()) const
  { Apply(X, Y); }

  // Override Xyce::Linear::Operator::apply
  int apply(const Linear::MultiVector& X, Linear::MultiVector& Y,
            Teuchos::ETransp mode = Teuchos::NO_TRANS) const;

  bool hasTransposeApply() const { return false; }

    //! Returns the result of a Tpetra::Operator inverse applied to a Tpetra::MultiVector X in Y.
  int ApplyInverse(const TpetraMultiVector& X, TpetraMultiVector& Y) const;
  int ApplyInverse(const Linear::MultiVector& X, Linear::MultiVector& Y) const;

    //! Returns the infinity norm of the global matrix.
  double NormInf() const;

  //! Returns a character string describing the operator
  const char * Label() const;

  //! Returns the current UseTranspose setting.
  bool UseTranspose() const;

  //! Returns true if the \e this object can provide an approximate Inf-norm, false otherwise.
  bool HasNormInf() const;

  //! Returns the Tpetra::Map object associated with the domain of this operator.
  Teuchos::RCP<const TpetraMap> getDomainMap() const;

  //! Returns the Tpetra::Map object associated with the range of this operator.
  Teuchos::RCP<const TpetraMap> getRangeMap() const;

  //! Returns the communicator.
  Teuchos::RCP<const Teuchos::Comm<int>> getComm() const;

private:
  bool isInitialized_;
  Teuchos::RCP<Xyce::Linear::Operator> linearOperatorRCPtr_;
  Teuchos::RCP<const Parallel::TpetraParMap> solutionMap_;
};

// Non-member constructor
RCP<MatrixFreeTpetraOperator> matrixFreeTpetraOperator(
    RCP<Xyce::Linear::Operator> linearOperator,
    RCP<const Parallel::ParMap> solutionMap
    );

} // namespace Linear
} // namespace Xyce

#endif // Xyce_N_LAS_MatrixFreeTpetraOperator_h
