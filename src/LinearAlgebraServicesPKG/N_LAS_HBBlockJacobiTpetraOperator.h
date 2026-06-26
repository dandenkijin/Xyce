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
// Purpose        : Tpetra Operator for HB block Jacobi preconditioner.
//                  Migrated from HBBlockJacobiEpetraOperator for Trilinos 17.x.
//
// Creator       : Migrated from Epetra for Trilinos 17.x compatibility
//
// Creation Date  : 2026
//
//-----------------------------------------------------------------------------

#ifndef Xyce_N_LAS_HBBlockJacobiTpetraOperator_h
#define Xyce_N_LAS_HBBlockJacobiTpetraOperator_h

#include <vector>
#include <Teuchos_RCP.hpp>
#include <Tpetra_Map.hpp>
#include <Tpetra_MultiVector.hpp>
#include <Tpetra_Import.hpp>
#include <Tpetra_Export.hpp>
#include <Amesos2.hpp>
#include <N_LAS_Matrix.h>
#include <N_LAS_FilteredMatrix.h>
#include <N_LAS_TpetraVector.h>
#include <N_LAS_TpetraHelpers.h>
#include <N_LAS_fwd.h>
#include <N_LOA_HBLoader.h>

namespace Xyce {
namespace Linear {

// Tpetra type traits for Xyce
using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraMap = Tpetra::Map<LO,GO,Node>;
using TpetraImport = Tpetra::Import<LO,GO,Node>;
using TpetraExport = Tpetra::Export<LO,GO,Node>;
using TpetraMultiVector = Tpetra::MultiVector<Scalar,LO,GO,Node>;
using TpetraCrsMatrix = Tpetra::CrsMatrix<Scalar,LO,GO,Node>;
using TpetraOperator = Tpetra::Operator<Scalar,LO,GO,Node>;

class HBBlockJacobiPrecond;

//-----------------------------------------------------------------------------
// Class         : HBBlockJacobiTpetraOperator
// Purpose       : Tpetra Operator for HB block Jacobi preconditioner.
//                 apply() applies M^{-1}*x where M is the block Jacobi
//                 preconditioner using Amesos2 direct solves per block.
// Special Notes : Migrated from HBBlockJacobiEpetraOperator for Trilinos 17.x
//-----------------------------------------------------------------------------
class HBBlockJacobiTpetraOperator
{

public:

  HBBlockJacobiTpetraOperator();

  virtual ~HBBlockJacobiTpetraOperator();

  void initialize(
      const std::vector<Teuchos::RCP<Amesos2::Solver<TpetraCrsMatrix,TpetraMultiVector>>>& amesos2Solvers,
      const Teuchos::RCP<Loader::HBLoader>& hbLoader,
      const Teuchos::RCP<HBBuilder>& hbBuilder,
      const std::vector<double>& freqs,
      const std::pair<int,int>& localRange,
      const int N,
      const bool hbOsc
      );

  //! Apply the block Jacobi preconditioner using Tpetra vectors
  void apply(const TpetraMultiVector& X, TpetraMultiVector& Y) const;

  //! Apply the block Jacobi preconditioner using Xyce MultiVector
  int ApplyBlockJacobiMV(const MultiVector& X, MultiVector& Y) const;

  //! Return as Tpetra::Operator (returns null — not a Tpetra::Operator subclass)
  Teuchos::RCP<TpetraOperator> tpetraOperator() const { return Teuchos::null; }

private:
  bool isInitialized_, hbOsc_;
  int N_, M_, numAugRows_;
  std::pair<int,int> myN_;
  std::vector<double> freqs_;
  std::vector<Teuchos::RCP<Amesos2::Solver<TpetraCrsMatrix,TpetraMultiVector>> > amesos2Ptr_;
  Teuchos::RCP<Loader::HBLoader> hbLoader_;
  Teuchos::RCP<HBBuilder> hbBuilder_;

  // Tpetra Map for domain/range (const, from TpetraParMap)
  Teuchos::RCP<const TpetraMap> tpetraMap_;

  // Serialized objects for transferring RHS and solution vectors.
  // One per processor, so each proc can gather to itself for its own block solves.
  std::vector<Teuchos::RCP<const TpetraMap> > serialTpetraMap_;
  mutable std::vector<Teuchos::RCP<TpetraImport> > serialImporter_;
  mutable Teuchos::RCP<TpetraMultiVector> serialX_, serialY_;

  // Per-block RHS and solution vectors (created during initialize)
  std::vector<Teuchos::RCP<TpetraMultiVector> > blockRHS_;
  std::vector<Teuchos::RCP<TpetraMultiVector> > blockSoln_;

  friend class HBBlockJacobiPrecond;
};

} // namespace Linear
} // namespace Xyce

#endif // Xyce_N_LAS_HBBlockJacobiTpetraOperator_h
