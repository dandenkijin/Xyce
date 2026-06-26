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

#ifndef Xyce_N_LAS_TpetraBlockMatrix_h
#define Xyce_N_LAS_TpetraBlockMatrix_h

#include <vector>

#include <N_LAS_fwd.h>
#include <N_LAS_BlockMatrix.h>
#include <N_LAS_TpetraMatrix.h>
#include <N_LAS_TpetraHelpers.h>

#include <Kokkos_Core.hpp>
#include <Tpetra_KokkosCompat_ClassicNodeAPI_Wrapper.hpp>
#include <Teuchos_RCP.hpp>
#include <Tpetra_CrsMatrix.hpp>

using Teuchos::RCP;

namespace Xyce {
namespace Linear {

using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraCrsMatrix = Tpetra::CrsMatrix<Scalar, LO, GO, Node>;

class TpetraBlockMatrix : public BlockMatrix, public TpetraMatrixAccess
{
 public:
  TpetraBlockMatrix();

  TpetraBlockMatrix( int size,
                     int offset,
                     const std::vector< std::vector<int> > & blockColumns,
                     const Graph* globalGraph,
                     const Graph* subBlockGraph,
                     int augmentCount = 0 );

  virtual ~TpetraBlockMatrix();

  void add( const Matrix & A );
  void matvec(bool transA, const MultiVector & x, MultiVector & y) const;
  void linearCombo( const double a, const Matrix & A, const double b, const Matrix & B);
  void getDiagonal(Vector & diagonal) const;
  bool replaceDiagonal(const Vector & vec);

  int getRowLength(int row) const { return aDCRSMatrix_->getGlobalNumEntries(); }
  int getLocalRowLength(int row) const { return aDCRSMatrix_->getLocalNumEntries(); }

  int getLocalRowView(int lidRow, int& numEntries, double*& values, int*& indices) const;
  void getRowCopy(long long row, int length, int & numEntries, double * coeffs, long long * colIndices) const;
  void getLocalRowCopy(int row, int length, int & numEntries, double * coeffs, int * colIndices) const;

  int getNumRows() const { return aDCRSMatrix_->getGlobalNumRows(); }
  int getLocalNumRows() const { return aDCRSMatrix_->getLocalNumRows(); }

  bool addIntoLocalRow(int row, int length, const double * coeffs, const int * colIndices);
  bool putLocalRow(int row, int length, const double * coeffs, const int * colIndices);
  void writeToFile(const char * filename, bool useLIDs = false, bool mmFormat=false ) const {}

  const Parallel::ParMap* getColMap( const Parallel::Communicator& comm ) const;
  const Graph* getGraph() const { return baseGraph_; }

  int setUseTranspose(bool useTranspose) { return 0; }
  bool useTranspose() const { return false; }

  void put(double s);
  void scale(double scaleFactor) { aDCRSMatrix_->scale(scaleFactor); }
  void print(std::ostream &os) const;

  bool putRow(long long row, int length, const double * coeffs, const long long * colIndices);
  double * returnRawEntryPointer(int lidRow, int lidCol) { return 0; }
  void fillComplete() {}

  Matrix & block( int row, int col );
  const Matrix & block( int row, int col ) const;

  int blockSize() const { return blockSize_; }
  int numBlockRows() const { return numBlockRows_; }

  void replaceAugmentedRow(long long rowGID, int length, double * coeffs, long long * colIndices);
  void replaceAugmentedColumn(long long augmentedColumn, const BlockVector & vec);
  void assembleGlobalMatrix();

  TpetraCrsMatrix & tpetraObj() { return *aDCRSMatrix_; }
  const TpetraCrsMatrix & tpetraObj() const { return *aDCRSMatrix_; }

 private:
  void processError(const std::string& methodMsg, int error) const;

  TpetraCrsMatrix * aDCRSMatrix_;
  mutable const Parallel::ParMap *aColMap_;
  const Graph *baseGraph_;
  bool isOwned_;

  bool blocksViewGlobalMat_;
  const int blockSize_;
  const int offset_;
  const int numBlockRows_;
  const int augmentCount_;

  std::vector<long long> augmentGIDs_, baseNumCols_, baseIndices_;
  const std::vector< std::vector<int> > cols_;
  std::vector< std::vector<Teuchos::RCP<TpetraMatrix> > > blocks_;
};

} // namespace Linear
} // namespace Xyce

#endif
