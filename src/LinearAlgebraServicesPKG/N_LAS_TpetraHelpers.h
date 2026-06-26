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
// Purpose        : This is collection of non-member functions that help
//                  in the construction of block linear systems, like those
//                  found in AC or HB analysis.
//
// Special Notes  :
//
// Creator        : Heidi Thornquist, SNL, Electrical Systems Modeling
//
// Creation Date  : 06/22/11
//
//
//
//
//-----------------------------------------------------------------------------

#ifndef  Xyce_LAS_TPETRAHELPERS_H
#define  Xyce_LAS_TPETRAHELPERS_H

// ---------- Standard Includes ----------
#include <vector>
#include <string>
// ----------   Xyce Includes   ----------

#include <N_LAS_fwd.h>
#include <Kokkos_Core.hpp>
#include <Tpetra_KokkosCompat_ClassicNodeAPI_Wrapper.hpp>
#include <Teuchos_RCP.hpp>

#include <Tpetra_MultiVector.hpp>
#include <Tpetra_CrsMatrix.hpp>
#include <Tpetra_Operator.hpp>

// ---------- Forward Declarations ----------

// Tpetra type traits for Xyce
using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

namespace Xyce {
namespace Linear {

// Forward declaration
class TpetraMultiVecImpl;

// Helper function for writing Tpetra::Operator to file
void writeToFile(const Tpetra::Operator<Scalar,LO,GO,Node>& op, std::string prefix,
                 int file_number, bool write_map);

// Helper function for writing Tpetra::MultiVector to file
void writeToFile( const Tpetra::MultiVector<Scalar,LO,GO,Node>& vector, const char * filename,
                  bool useLIDs=false, bool mmFormat=false );

//-----------------------------------------------------------------------------
// Class         : TpetraMatrixAccess
// Purpose       : Class defining tpetraObj() methods for matrix classes.
// Special Notes : Wraps Tpetra::CrsMatrix for Trilinos 17.x compatibility.
// Creator       : Heidi Thornquist, SNL, Electrical Systems Modeling
// Creation Date : 1/4/2021
//-----------------------------------------------------------------------------
class TpetraMatrixAccess
{
  public:

  // Tpetra type traits for Xyce
  using Scalar = double;
  using LO = int;
  using GO = long long;
  using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

  // Empty constructor
  TpetraMatrixAccess() {}
  virtual ~TpetraMatrixAccess() {}

  virtual Tpetra::CrsMatrix<Scalar,LO,GO,Node> & tpetraObj() = 0;
  virtual const Tpetra::CrsMatrix<Scalar,LO,GO,Node> & tpetraObj() const = 0;
};

//-----------------------------------------------------------------------------
// Class         : TpetraVectorAccess
// Purpose       : Class defining tpetraObj() methods for vector classes.
// Special Notes : Wraps Tpetra::MultiVector for Trilinos 17.x compatibility.
// Creator       : Heidi Thornquist, SNL, Electrical Systems Modeling
// Creation Date : 1/4/2021
//-----------------------------------------------------------------------------
class TpetraVectorAccess
{
  public:

  // Tpetra type traits for Xyce
  using Scalar = double;
  using LO = int;
  using GO = long long;
  using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

  // Empty constructor
  TpetraVectorAccess() {}
  virtual ~TpetraVectorAccess() {}

  virtual Tpetra::MultiVector<Scalar,LO,GO,Node>& tpetraObj() = 0;
  virtual const Tpetra::MultiVector<Scalar,LO,GO,Node>& tpetraObj() const = 0;
  virtual Tpetra::MultiVector<Scalar,LO,GO,Node>& tpetraOverlapObj() = 0;
  virtual const Tpetra::MultiVector<Scalar,LO,GO,Node>& tpetraOverlapObj() const = 0;
};

//-----------------------------------------------------------------------------
// Class         : TpetraTransOp
// Purpose       : Class for swapping an operator and its transpose.
//               : This is needed for performing adjoint solves using Belos.
// Special Notes : Migrated to Tpetra for Trilinos 17.x compatibility.
// Creator       : Heidi Thornquist, SNL, Electrical Systems Modeling
// Creation Date : 2/17/2015
//-----------------------------------------------------------------------------
class TpetraTransOp : public virtual Tpetra::Operator<Scalar,LO,GO,Node>
  {
  public:
    // Tpetra type traits for Xyce
    using Scalar = double;
    using LO = int;
    using GO = long long;
    using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

    /// Basic constructor.
    ///
    /// \param Op [in/out] The operator to wrap.  TpetraTransOp's
    ///   apply() method will invoke this operator's apply()
    ///   method with transpose.
    TpetraTransOp (const Teuchos::RCP<Tpetra::Operator<Scalar,LO,GO,Node>>& Op);

    //! Virtual destructor, for memory safety of derived classes.
    virtual ~TpetraTransOp() {};

    //! Whether the operator knows how to apply its transpose.
    bool hasTransposeApply() const {
      return true;
    }

    //! Apply the transpose of the operator to X, putting the result in Y.
    void
    apply (const Tpetra::MultiVector<Scalar,LO,GO,Node> &X,
           Tpetra::MultiVector<Scalar,LO,GO,Node> &Y,
           Teuchos::ETransp mode = Teuchos::NO_TRANS,
           Scalar alpha = Teuchos::ScalarTraits<Scalar>::one(),
           Scalar beta = Teuchos::ScalarTraits<Scalar>::zero()) const;

    //! Return a human-readable string describing the operator.
    std::string description() const {
      return "Tpetra::Operator applying A^{T} as A";
    }

    //! Return the current UseTranspose setting.
    bool useTranspose() const { return false; }

    void setUseTranspose (bool /*useTranspose_in*/) {
      // Tpetra::Operator doesn't support setUseTranspose().
      // Transpose is handled by the solver via ParameterList.
    }

    //! Return the Tpetra::Map object representing the domain of this operator.
    Teuchos::RCP<const Tpetra::Map<LO,GO,Node>> getDomainMap() const {
      return tpetraOp_->getDomainMap();
    }

    //! Return the Tpetra::Map object representing the range of this operator.
    Teuchos::RCP<const Tpetra::Map<LO,GO,Node>> getRangeMap() const {
      return tpetraOp_->getRangeMap();
    }

    //! Return the communicator.
    Teuchos::RCP<const Teuchos::Comm<int>> getComm() const {
      return tpetraOp_->getDomainMap()->getComm();
    }

  private:
    //! The underlying operator that this TpetraTransOp instance wraps.
    Teuchos::RCP<Tpetra::Operator<Scalar,LO,GO,Node>> tpetraOp_;
};

} // namespace Linear
} // namespace Xyce

#endif
