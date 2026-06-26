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

#ifndef Xyce_N_LAS_TpetraMatrix_h
#define Xyce_N_LAS_TpetraMatrix_h

// ---------- Standard Includes ----------
#include <string>

// ----------   Xyce Includes   ----------
#include <N_LAS_fwd.h>
#include <N_PDS_fwd.h>

#include <N_LAS_Matrix.h>
#include <N_LAS_TpetraHelpers.h>

// ---------- Trilinos Includes ----------
#include <Kokkos_Core.hpp>
#include <Tpetra_KokkosCompat_ClassicNodeAPI_Wrapper.hpp>
#include <Teuchos_RCP.hpp>
#include <Tpetra_CrsMatrix.hpp>

namespace Xyce {
namespace Linear {

// Tpetra type traits for Xyce
using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraCrsMatrix = Tpetra::CrsMatrix<Scalar, LO, GO, Node>;
using TpetraMap = Tpetra::Map<LO, GO, Node>;
using TpetraExport = Tpetra::Export<LO, GO, Node>;
using TpetraImport = Tpetra::Import<LO, GO, Node>;

class TpetraGraph;

class TpetraMatrix : public Matrix, public TpetraMatrixAccess
{
public:
  TpetraMatrix();
  TpetraMatrix( const Graph* overlapGraph, const Graph* baseGraph );
  TpetraMatrix( TpetraCrsMatrix * origMatrix, bool isOwned = true );
  virtual ~TpetraMatrix();

  int setUseTranspose(bool useTranspose);
  bool useTranspose() const;

  void fillComplete();

  // Overlapped matrix methods
  int getLocalNumRowsOverlap() const;
  void addOverlap(const Matrix& A);
  bool putRow(long long row, int length, const double * coeffs, const long long * colIndices);
  void replaceLocalRow(int row, int length, double * coeffs, int * colIndices);
  bool sumIntoLocalRow(int row, int length, const double * coeffs, const int * colIndices);
  int extractLocalRowView(int lidRow, int& numEntries, double*& values, int*& indices) const;
  double * returnRawEntryPointer(int lidRow, int lidCol);
  double * operator()(int row, int col_offset);
  const double * operator()(int row, int col_offset) const;
  const Parallel::ParMap* getOverlapColMap(const Parallel::Communicator& comm);
  const Graph* getOverlapGraph() const { return overlapGraph_; }

  // Assembled matrix methods
  void add(const Matrix & A);
  void matvec(bool transA, const MultiVector & x, MultiVector & y) const;
  void linearCombo(const double a, const Matrix & A, const double b, const Matrix & B);
  void getDiagonal(Vector & diagonal) const;
  bool replaceDiagonal(const Vector & vec);
  int getRowLength(int row) const;
  int getLocalRowLength(int row) const;
  int getLocalRowView(int lidRow, int& numEntries, double*& values, int*& indices) const;
  void getRowCopy(long long row, int length, int & numEntries, double * coeffs, long long * colIndices) const;
  void getLocalRowCopy(int row, int length, int & numEntries, double * coeffs, int * colIndices) const;
  int getNumRows() const;
  int getLocalNumRows() const;
  bool addIntoLocalRow(int row, int length, const double * coeffs, const int * colIndices);
  bool putLocalRow(int row, int length, const double * coeffs, const int * colIndices);
  void writeToFile(const char * filename, bool useLIDs = false, bool mmFormat=false ) const;
  const Parallel::ParMap* getColMap(const Parallel::Communicator& comm) const;
  const Graph* getGraph() const { return baseGraph_; }

  // Tpetra access
  TpetraCrsMatrix & tpetraObj() { return *aDCRSMatrix_; }
  const TpetraCrsMatrix & tpetraObj() const { return *aDCRSMatrix_; }

  void put(double s);
  void scale(double scaleFactor);
  void print(std::ostream &os) const;

protected:
  TpetraCrsMatrix * aDCRSMatrix_;
  TpetraCrsMatrix * oDCRSMatrix_;

  TpetraExport * exporter_;

  mutable const Parallel::ParMap *aColMap_, *oColMap_;
  const Graph *overlapGraph_, *baseGraph_;
  bool isOwned_;
  bool useTranspose_ = false;

private:
  TpetraMatrix(const Matrix & right);
  TpetraMatrix & operator = (const Matrix & right);
  bool operator == (const TpetraMatrix & right) const;
  bool operator != (const TpetraMatrix & right) const;
  void processError(std::string methodMsg, int error) const;
};

} // namespace Linear
} // namespace Xyce

#endif
