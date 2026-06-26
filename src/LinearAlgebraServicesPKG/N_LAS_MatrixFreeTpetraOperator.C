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
// Purpose        :
//
// Creator        : Todd Coffey, 1414
//
// Creation Date  : 09/04/08
//
//
//
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>


// ---------- Standard Includes ----------

// ----------   Xyce Includes   ----------

#include <N_ERH_ErrorMgr.h>

#include <N_LAS_Operator.h>
#include <N_LAS_TpetraMultiVector.h>
#include <N_LAS_MatrixFreeTpetraOperator.h>

#include <N_PDS_Comm.h>
#include <N_PDS_TpetraParMap.h>
#include <N_PDS_TpetraMPIComm.h>
#include <N_PDS_TpetraSerialComm.h>
#include <N_LAS_Vector.h>

namespace Xyce {
namespace Linear {

//-----------------------------------------------------------------------------
// Function      : matrixFreeTpetraOperator
// Purpose       : non-member constructor
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
RCP<MatrixFreeTpetraOperator> matrixFreeTpetraOperator(
    RCP<Operator> linearOperator,
    RCP<const Parallel::ParMap> solutionMap
    )
{
  RCP<MatrixFreeTpetraOperator> tpetraOperator =
    rcp(new MatrixFreeTpetraOperator);
  tpetraOperator->initialize(linearOperator,
      solutionMap
      );
  return tpetraOperator;
}


//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::MatrixFreeTpetraOperator
// Purpose       : Constructor
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
MatrixFreeTpetraOperator::MatrixFreeTpetraOperator()
{
  isInitialized_ = false;
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::MatrixFreeTpetraOperator
// Purpose       : Destructor
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
MatrixFreeTpetraOperator::~MatrixFreeTpetraOperator()
{
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::initialize
// Purpose       : Initialization
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
void MatrixFreeTpetraOperator::initialize(
      RCP<Xyce::Linear::Operator> linearOperator,
      RCP<const Parallel::ParMap> solutionMap
    )
{
  linearOperatorRCPtr_ = linearOperator;
  solutionMap_ = Teuchos::rcp_dynamic_cast<const Parallel::TpetraParMap>(solutionMap);
  isInitialized_ = true;
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::SetUseTranspose
// Purpose       : Define if transpose Apply and ApplyInverse is to be used.
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
int MatrixFreeTpetraOperator::SetUseTranspose(bool UseTranspose)
{
  // This is not supported for the HB load layers.
  return -1;
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::Apply
// Purpose       : Apply matrix free operator with Tpetra::MultiVectors
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
int MatrixFreeTpetraOperator::Apply(
  const TpetraMultiVector& X,
  TpetraMultiVector& Y
  ) const
{
  // Convert these to Linear::MultiVectors and call the other Apply

  // COPY the multi-vector data into new objects on the stack.
  // COPY the multi-vector data into new objects on the heap
  using MV = Tpetra::MultiVector<Scalar,LO,GO,Node>;
  Teuchos::RCP<TpetraMultiVector> Xcopy = Teuchos::rcp(new MV(X));
  Teuchos::RCP<TpetraMultiVector> Ycopy = Teuchos::rcp(new MV(Y));
  Linear::TpetraMultiVecImpl las_X(Xcopy.get(), true); // this co-ops the Tpetra::MultiVector and uses (and owns) its memory
  Linear::TpetraMultiVecImpl las_Y(Ycopy.get(), true); // this co-ops the Tpetra::MultiVector and uses (and owns) its memory
  int status = Apply(las_X,las_Y);
  // COPY the Ycopy data back into Y
  Y = las_Y.tpetraObj();
  return(status);
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::Apply
// Purpose       : Apply matrix free operator with Linear::MultiVectors
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
int MatrixFreeTpetraOperator::Apply(
  const Linear::MultiVector& X,
  Linear::MultiVector& Y
  ) const
{
  if (!isInitialized_)
  {
    Report::DevelFatal0().in("MatrixFreeTpetraOperator::Apply")
      << "I'm not initialized!";
  }

  // Use Xyce::Linear::Operator::apply (not Tpetra::Operator::apply)
  const Xyce::Linear::Operator* op = linearOperatorRCPtr_.get();
  int status = op->Xyce::Linear::Operator::apply(X, Y);

  return status;
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::apply
// Purpose       : Apply matrix free operator (Xyce::Linear::Operator interface)
// Special Notes : Routes to Apply()
// Scope         : public
// Creator       : denkijin
// Creation Date : 2026-06-25
//-----------------------------------------------------------------------------
int MatrixFreeTpetraOperator::apply(
  const Linear::MultiVector& X,
  Linear::MultiVector& Y,
  Teuchos::ETransp mode
  ) const
{
  return Apply(X, Y);
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::ApplyInverse
// Purpose       : Apply inverse of matrix free operator with Tpetra::MultiVectors
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
int MatrixFreeTpetraOperator::ApplyInverse(
  const TpetraMultiVector& X,
  TpetraMultiVector& Y
  ) const
{
  Report::DevelFatal0().in("MatrixFreeTpetraOperator::ApplyInverse")
    << "is not supported!";
  return -1;
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::ApplyInverse
// Purpose       : Apply inverse of matrix free operator with Linear::MultiVectors
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
int MatrixFreeTpetraOperator::ApplyInverse(
  const Linear::MultiVector& X,
  Linear::MultiVector& Y
  ) const
{
  Report::DevelFatal0().in("MatrixFreeTpetraOperator::ApplyInverse")
    << "is not supported!";
  return -1;
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::NormInf
// Purpose       : Norm Inf of matrix
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
double MatrixFreeTpetraOperator::NormInf() const
{
  Report::DevelFatal0().in("MatrixFreeTpetraOperator::NormInf")
    << "is not supported!";
  return -1.0;
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::Label
// Purpose       : Label for operator
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
const char * MatrixFreeTpetraOperator::Label() const
{
  return "Matrix Free Harmonic Balance Tpetra Operator";
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::UseTranspose
// Purpose       : Query for useTranspose setting
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
bool MatrixFreeTpetraOperator::UseTranspose() const
{
  // Use Transpose is not supported, so always return false.
  return false;
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::HasNormInf
// Purpose       : Query for normInf support
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
bool MatrixFreeTpetraOperator::HasNormInf() const
{
  // Norm Inf is not supported, so always return false.
  return false;
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::getDomainMap
// Purpose       : Return Tpetra::Map corresponding to domain of operator
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
Teuchos::RCP<const TpetraMap> MatrixFreeTpetraOperator::getDomainMap() const
{
  if (!isInitialized_)
  {
    Report::DevelFatal0().in("MatrixFreeTpetraOperator::getDomainMap")
      << "I'm not initialized!";
  }
  return Teuchos::rcp_dynamic_cast<const TpetraMap>(solutionMap_->tpetraMap());
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::getRangeMap
// Purpose       : Return Tpetra::Map corresponding to range of operator
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
Teuchos::RCP<const TpetraMap> MatrixFreeTpetraOperator::getRangeMap() const
{
  if (!isInitialized_)
  {
    Report::DevelFatal0().in("MatrixFreeTpetraOperator::getRangeMap")
      << "I'm not initialized!";
  }
  return Teuchos::rcp_dynamic_cast<const TpetraMap>(solutionMap_->tpetraMap());
}

//-----------------------------------------------------------------------------
// Function      : MatrixFreeTpetraOperator::getComm
// Purpose       : Return communicator
// Special Notes :
// Scope         : public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/4/08
//-----------------------------------------------------------------------------
Teuchos::RCP<const Teuchos::Comm<int>> MatrixFreeTpetraOperator::getComm() const
{
  if (!isInitialized_)
  {
    Report::DevelFatal0().in("MatrixFreeTpetraOperator::getComm")
      << "I'm not initialized!";
  }
  // Extract Teuchos::Comm directly from the Tpetra map.
  return solutionMap_->tpetraMap()->getComm();
}

} // namespace Linear
} // namespace Xyce
