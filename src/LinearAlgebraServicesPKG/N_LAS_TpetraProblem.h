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
// Purpose        : interface to linear problem
//
// Special Notes  :
//
// Creator        : Robert Hoekstra, SNL, Parallel Computational Sciences
//
// Creation Date  : 05/17/04
//
//
//
//
//-----------------------------------------------------------------------------

#ifndef Xyce_N_LAS_TpetraProblem_h
#define Xyce_N_LAS_TpetraProblem_h

#include <N_LAS_fwd.h>
#include <N_PDS_fwd.h>
#include <N_PDS_ParMap.h>

#include <N_LAS_Problem.h>

// ---------- Trilinos Includes ----------
#include <Kokkos_Core.hpp>
#include <Tpetra_KokkosCompat_ClassicNodeAPI_Wrapper.hpp>
#include <Teuchos_RCP.hpp>
#include <Tpetra_Operator.hpp>
#include <Tpetra_CrsMatrix.hpp>

namespace Xyce {
namespace Linear {

// Tpetra type traits for Xyce
using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraOperator = Tpetra::Operator<Scalar,LO, GO, Node>;
using TpetraCrsMatrix = Tpetra::CrsMatrix<Scalar,LO, GO, Node>;

//-----------------------------------------------------------------------------
// Class         : TpetraProblem
// Purpose       : interface to Tpetra linear problem
// Special Notes :
// Creator       : Robert Hoekstra, SNL, Parallel Compuational Sciences
// Creation Date : 05/17/04
// Modified      : Migrated from Epetra_LinearProblem to Tpetra::Operator for
//                 Trilinos 17.x compatibility.
//-----------------------------------------------------------------------------
class TpetraProblem : public Problem
{
public:

  //Constructors
  TpetraProblem( Operator* Op, MultiVector* x, MultiVector* b );
  TpetraProblem( Matrix* A, MultiVector* x, MultiVector* b );

  // Tpetra constructor from existing Operator
  TpetraProblem( const Teuchos::RCP<TpetraOperator>& tpetraOp );

  //Destructor
  virtual ~TpetraProblem();

  TpetraOperator & tpetraObj() { return *tpetraOp_; }
  const TpetraCrsMatrix & tpetraCrsMatrixObj() const { return *tpetraCrsMatrix_; }

private:

  bool isOwned_;

  Teuchos::RCP<TpetraOperator> tpetraOp_;
  Teuchos::RCP<TpetraCrsMatrix> tpetraCrsMatrix_;
};

} // namespace Linear
} // namespace Xyce

#endif
