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
// Purpose        : Implementation file for Tpetra-based block sparse matrix.
//
// Special Notes  : Migrated from Epetra to Tpetra for Trilinos 17.x
//                 compatibility. Stores a 2D grid of TpetraMatrix blocks
//                 and an assembled global TpetraCrsMatrix.
//
// Creator       : Trilinos 17.x Migration
// Creation Date  : 2026
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>
#include <algorithm>
#include <vector>

#include <N_UTL_fwd.h>
#include <N_ERH_ErrorMgr.h>
#include <N_LAS_TpetraBlockMatrix.h>
#include <N_LAS_TpetraMatrix.h>
#include <N_LAS_TpetraBlockVector.h>
#include <N_LAS_Graph.h>
#include <N_PDS_TpetraParMap.h>
#include <N_UTL_FeatureTest.h>

#include <Tpetra_CrsMatrix.hpp>
#include <Tpetra_Map.hpp>

namespace Xyce {
namespace Linear {

using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraCrsMatrix = Tpetra::CrsMatrix<Scalar, LO, GO, Node>;
using TpetraMap = Tpetra::Map<LO, GO, Node>;

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::TpetraBlockMatrix
// Purpose       : Default constructor
// Special Notes :
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
TpetraBlockMatrix::TpetraBlockMatrix()
  : aDCRSMatrix_(0),
    aColMap_(0),
    baseGraph_(0),
    isOwned_(false),
    blocksViewGlobalMat_(false),
    blockSize_(0),
    offset_(0),
    numBlockRows_(0),
    augmentCount_(0)
{
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::TpetraBlockMatrix
// Purpose       : Constructor from block structure and graphs
// Special Notes : Creates a 2D grid of TpetraMatrix blocks and an assembled
//                 global TpetraCrsMatrix from the global graph.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
TpetraBlockMatrix::TpetraBlockMatrix(
  int size,
  int offset,
  const std::vector< std::vector<int> > & blockColumns,
  const Graph* globalGraph,
  const Graph* subBlockGraph,
  int augmentCount)
  : aDCRSMatrix_(0),
    aColMap_(0),
    baseGraph_(globalGraph),
    isOwned_(true),
    blocksViewGlobalMat_(false),
    blockSize_(size),
    offset_(offset),
    numBlockRows_(blockColumns.size()),
    augmentCount_(augmentCount),
    cols_(blockColumns)
{
  // Create assembled global matrix from the global graph.
  // The global graph provides the row map for the assembled matrix.
  if (globalGraph)
  {
    const Parallel::ParMap* pmap = globalGraph->pmap();
    if (pmap)
    {
      const Parallel::TpetraParMap* t_pmap =
        dynamic_cast<const Parallel::TpetraParMap*>(pmap);
      if (t_pmap)
      {
        Teuchos::RCP<const TpetraMap> tpetraMap = t_pmap->tpetraMap();
        aDCRSMatrix_ = new TpetraCrsMatrix(tpetraMap, 0);
        aDCRSMatrix_->fillComplete();
      }
    }
  }

  // Create blocks - each block is a TpetraMatrix using the sub-block graph.
  for (int i = 0; i < numBlockRows_; ++i)
  {
    std::vector<Teuchos::RCP<TpetraMatrix>> rowBlocks;
    for (int j = 0; j < (int)blockColumns[i].size(); ++j)
    {
      TpetraMatrix* block = new TpetraMatrix(subBlockGraph, subBlockGraph);
      rowBlocks.push_back(Teuchos::rcp(block));
    }
    blocks_.push_back(rowBlocks);
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::~TpetraBlockMatrix
// Purpose       : Destructor
// Special Notes : Deletes the assembled global matrix if owned.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
TpetraBlockMatrix::~TpetraBlockMatrix()
{
  if (isOwned_ && aDCRSMatrix_)
    delete aDCRSMatrix_;

  if (aColMap_)
    delete aColMap_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::block
// Purpose       : Non-const block access
// Special Notes :
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
Matrix & TpetraBlockMatrix::block(int row, int col)
{
  return *blocks_[row][col];
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::block
// Purpose       : Const block access
// Special Notes :
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
const Matrix & TpetraBlockMatrix::block(int row, int col) const
{
  return *blocks_[row][col];
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::put
// Purpose       : Set all entries to a scalar value
// Special Notes : Sets both the assembled global matrix and all sub-blocks.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
void TpetraBlockMatrix::put(double s)
{
  if (aDCRSMatrix_)
  {
    aDCRSMatrix_->resumeFill();
    aDCRSMatrix_->setAllToScalar(s);
    aDCRSMatrix_->fillComplete();
  }

  // Also put scalar on all blocks
  for (int i = 0; i < numBlockRows_; ++i)
  {
    for (int j = 0; j < (int)blocks_[i].size(); ++j)
    {
      blocks_[i][j]->put(s);
    }
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::assembleGlobalMatrix
// Purpose       : Assemble the global matrix from the block structure
// Special Notes : For each block (i,j), copies entries from blocks_[i][j]
//                 into the assembled global matrix using offset-based indexing.
//                 After insertion, calls fillComplete() on the global matrix.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
void TpetraBlockMatrix::assembleGlobalMatrix()
{
  if (!aDCRSMatrix_ || !baseGraph_)
    return;

  // Clear the global matrix
  aDCRSMatrix_->resumeFill();
  aDCRSMatrix_->setAllToScalar(0.0);
  aDCRSMatrix_->fillComplete();

  // For each block, insert its entries into the global matrix
  for (int i = 0; i < numBlockRows_; ++i)
  {
    for (int j = 0; j < (int)blocks_[i].size(); ++j)
    {
      const TpetraMatrix* blockMat = blocks_[i][j].get();
      if (!blockMat)
        continue;

      int numRows = blockMat->getLocalNumRows();
      for (int row = 0; row < numRows; ++row)
      {
        int rowLength = blockMat->getLocalRowLength(row);
        if (rowLength <= 0)
          continue;

        std::vector<double> values(rowLength);
        std::vector<int> indices(rowLength);
        int numEntries = 0;
        blockMat->getLocalRowCopy(row, rowLength, numEntries,
                                  values.data(), indices.data());

        if (numEntries <= 0)
          continue;

        // Compute the global row index:
        // block row i starts at global row offset_ * i
        GO globalRow = (GO)(row + offset_ * i);

        // Compute the global column indices:
        // block column j starts at global col offset_ * j
        std::vector<GO> globalIndices(numEntries);
        for (int k = 0; k < numEntries; ++k)
        {
          globalIndices[k] = (GO)(indices[k] + offset_ * j);
        }

        // Insert into global matrix
        Teuchos::ArrayView<const GO> indicesView(globalIndices.data(), numEntries);
        Teuchos::ArrayView<const Scalar> valuesView(values.data(), numEntries);
        aDCRSMatrix_->sumIntoGlobalValues(globalRow, indicesView, valuesView);
      }
    }
  }

  aDCRSMatrix_->fillComplete();
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::print
// Purpose       : Print block matrix information
// Special Notes :
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
void TpetraBlockMatrix::print(std::ostream &os) const
{
  os << "TpetraBlockMatrix with " << numBlockRows_ << " block rows\n";
  if (aDCRSMatrix_)
  {
    os << "Assembled matrix: " << aDCRSMatrix_->getGlobalNumRows() << " x "
       << aDCRSMatrix_->getGlobalNumCols() << ", "
       << aDCRSMatrix_->getGlobalNumEntries() << " nnz\n";
  }
  for (int i = 0; i < numBlockRows_; ++i)
  {
    os << "Block row " << i << ": " << blocks_[i].size() << " blocks\n";
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::replaceAugmentedColumn
// Purpose       : Replace an augmented column with data from a block vector
// Special Notes : The augmented column corresponds to a specific block column
//                 index. Each block in that column is replaced with the
//                 corresponding block from the block vector.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
void TpetraBlockMatrix::replaceAugmentedColumn(long long augmentedColumn,
                                                const BlockVector & vec)
{
  if (!aDCRSMatrix_)
    return;

  // For each block row, replace the block at the augmented column
  // with the corresponding block from the block vector.
  for (int i = 0; i < numBlockRows_; ++i)
  {
    if (i < (int)blocks_.size() && augmentedColumn < (int)blocks_[i].size())
    {
      // Copy vector entries into the block matrix.
      // The block vector contains a single column representing the augmented column.
      const Vector & srcVec = vec.block(i);
      // Use global element iteration to copy entries into the block matrix.
      // The augmented column block is a 1x1 matrix representing the
      // connection between this block row and the augmented node.
      Teuchos::RCP<const TpetraVectorAccess> t_src =
        Teuchos::rcp_dynamic_cast<const TpetraVectorAccess>(
          Teuchos::rcpFromRef(srcVec));
      if (t_src.is_null())
        continue;

      const Tpetra::MultiVector<Scalar,LO,GO,Node> & tpetraVec = t_src->tpetraObj();
      int srcLen = tpetraVec.getLocalLength();
      auto map = tpetraVec.getMap();
      for (int lid = 0; lid < srcLen; ++lid)
      {
        GO gid = map->getGlobalElement(lid);
        double val = tpetraVec.getData(0)[lid];
        if (val != 0.0)
        {
          // The augmented block should have the correct GID mapping.
          // Use sumIntoGlobalValues with the GID.
          Teuchos::ArrayView<const GO> cols(&gid, 1);
          Teuchos::ArrayView<const Scalar> vals(&val, 1);
          blocks_[i][augmentedColumn]->tpetraObj().sumIntoGlobalValues(
            gid, cols(), vals());
        }
      }
    }
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::replaceAugmentedRow
// Purpose       : Replace entries in an augmented row using global IDs
// Special Notes : Uses replaceGlobalValues on the assembled matrix to replace
//                 the entries at the specified row GID.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
void TpetraBlockMatrix::replaceAugmentedRow(long long rowGID, int length,
                                             double * coeffs, long long * colIndices)
{
  if (!aDCRSMatrix_)
    return;

  // Convert long long column indices to GO for Tpetra API
  std::vector<GO> goColIndices(length);
  for (int k = 0; k < length; ++k)
  {
    goColIndices[k] = (GO)colIndices[k];
  }

  Teuchos::ArrayView<const Scalar> valuesView(coeffs, length);
  Teuchos::ArrayView<const GO> indicesView(goColIndices.data(), length);
  aDCRSMatrix_->replaceGlobalValues(rowGID, indicesView, valuesView);
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::add
// Purpose       : Add another matrix to this one
// Special Notes : If the other matrix is also a TpetraBlockMatrix, performs
//                 block-wise addition and reassembles the global matrix.
//                 Otherwise falls back to adding to blocks individually.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
void TpetraBlockMatrix::add(const Matrix & A)
{
  const TpetraBlockMatrix* t_A = dynamic_cast<const TpetraBlockMatrix*>(&A);
  if (t_A)
  {
    // Block-wise addition
    for (int i = 0; i < numBlockRows_ && i < t_A->numBlockRows_; ++i)
    {
      for (int j = 0; j < (int)blocks_[i].size() &&
                         j < (int)t_A->blocks_[i].size(); ++j)
      {
        blocks_[i][j]->add(*(t_A->blocks_[i][j]));
      }
    }
    // Reassemble global matrix
    assembleGlobalMatrix();
  }
  else
  {
    // Try adding as a TpetraMatrixAccess (direct Tpetra matrix)
    const TpetraMatrixAccess* t_A_m = dynamic_cast<const TpetraMatrixAccess*>(&A);
    if (t_A_m && aDCRSMatrix_)
    {
      // TpetraCrsMatrix doesn't have a direct add method.
      // Add the matrix to each diagonal block instead.
      for (int i = 0; i < numBlockRows_; ++i)
      {
        if (i < (int)blocks_[i].size())
        {
          blocks_[i][i]->add(A);
        }
      }
      assembleGlobalMatrix();
    }
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::linearCombo
// Purpose       : Compute this = a*A + b*B
// Special Notes : If both A and B are TpetraBlockMatrix, performs
//                 block-wise linear combination and reassembles.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
void TpetraBlockMatrix::linearCombo(const double a, const Matrix & A,
                                     const double b, const Matrix & B)
{
  const TpetraBlockMatrix* t_A = dynamic_cast<const TpetraBlockMatrix*>(&A);
  const TpetraBlockMatrix* t_B = dynamic_cast<const TpetraBlockMatrix*>(&B);

  if (t_A && t_B)
  {
    for (int i = 0; i < numBlockRows_; ++i)
    {
      for (int j = 0; j < (int)blocks_[i].size(); ++j)
      {
        if (j < (int)t_A->blocks_[i].size() &&
            j < (int)t_B->blocks_[i].size())
        {
          blocks_[i][j]->linearCombo(a, *(t_A->blocks_[i][j]),
                                     b, *(t_B->blocks_[i][j]));
        }
      }
    }
    assembleGlobalMatrix();
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::matvec
// Purpose       : Sparse matrix-vector multiply y = alpha*A*x + beta*y
// Special Notes : If x and y are TpetraBlockVector, performs block-wise
//                 matrix-vector multiply. Otherwise falls back to using
//                 the assembled global matrix.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
void TpetraBlockMatrix::matvec(bool transA, const MultiVector & x,
                                MultiVector & y) const
{
  const TpetraBlockVector* blockX = dynamic_cast<const TpetraBlockVector*>(&x);
  TpetraBlockVector* blockY = dynamic_cast<TpetraBlockVector*>(&y);

  if (blockX && blockY)
  {
    // Block-wise matrix-vector multiply
    int numBlocks = blockX->blockCount();
    for (int i = 0; i < numBlockRows_; ++i)
    {
      // Zero out y_i
      blockY->block(i).putScalar(0.0);

      for (int j = 0; j < numBlocks && j < (int)blocks_[i].size(); ++j)
      {
        // y_i += blocks_[i][j] * x_j
        blocks_[i][j]->matvec(transA, blockX->block(j), blockY->block(i));
      }
    }
  }
  else
  {
    // Fall back to using the assembled global matrix
    if (aDCRSMatrix_)
    {
      const TpetraVectorAccess* t_x = dynamic_cast<const TpetraVectorAccess*>(&x);
      TpetraVectorAccess* t_y = dynamic_cast<TpetraVectorAccess*>(&y);
      if (t_x && t_y)
      {
        aDCRSMatrix_->apply(t_x->tpetraObj(), t_y->tpetraObj(),
                           transA ? Teuchos::TRANS : Teuchos::NO_TRANS);
      }
    }
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::getDiagonal
// Purpose       : Extract the diagonal of the matrix into a vector
// Special Notes : Uses TpetraCrsMatrix::getLocalDiagCopy on the assembled
//                 matrix.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
void TpetraBlockMatrix::getDiagonal(Vector & diagonal) const
{
  if (aDCRSMatrix_)
  {
    const TpetraVectorAccess* t_diag =
      dynamic_cast<const TpetraVectorAccess*>(&diagonal);
    if (t_diag)
    {
      // Extract diagonal manually using getLocalRowView
      int numLocalRows = aDCRSMatrix_->getLocalNumRows();
      for (int i = 0; i < numLocalRows; ++i)
      {
        GO globalRow = aDCRSMatrix_->getRowMap()->getGlobalElement(i);
        typename TpetraCrsMatrix::local_inds_host_view_type indView;
        typename TpetraCrsMatrix::values_host_view_type valView;
        aDCRSMatrix_->getLocalRowView(i, indView, valView);
        for (size_t j = 0; j < indView.size(); ++j)
        {
          if (indView[j] == globalRow)
          {
            diagonal.sumElementByGlobalIndex(globalRow, valView[j]);
            break;
          }
        }
      }
    }
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::replaceDiagonal
// Purpose       : Replace the diagonal of the matrix
// Special Notes : TpetraCrsMatrix doesn't have a direct replaceDiagonal.
//                 Extracts the diagonal, modifies it, and puts it back.
//                 Currently returns false (not fully implemented).
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
bool TpetraBlockMatrix::replaceDiagonal(const Vector & vec)
{
  if (aDCRSMatrix_)
  {
    const TpetraVectorAccess* t_vec =
      dynamic_cast<const TpetraVectorAccess*>(&vec);
    if (t_vec)
    {
      // TpetraCrsMatrix doesn't have a direct replaceDiagonal method.
      // We would need to extract the diagonal, modify it, and put it back
      // row by row. For now, return false to indicate unsupported.
      return false;
    }
  }
  return false;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::getLocalRowView
// Purpose       : Get a view of a local row (non-const)
// Special Notes : Uses getRowCopy on the assembled TpetraCrsMatrix since
//                 Tpetra doesn't provide a direct row view API.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
int TpetraBlockMatrix::getLocalRowView(int lidRow, int& numEntries,
                                        double*& values, int*& indices) const
{
  if (aDCRSMatrix_)
  {
    size_t numEntriesSizeT = 0;
    // Use a large enough buffer for the row extraction
    int maxEntries = aDCRSMatrix_->getLocalMaxNumRowEntries();

    // Tpetra getLocalRowCopy uses Kokkos host views.
    // Pre-allocate output vectors and create views wrapping them.
    std::vector<int> colIndVec(maxEntries);
    std::vector<double> valVec(maxEntries);
    using inds_view = TpetraCrsMatrix::nonconst_local_inds_host_view_type;
    using vals_view = TpetraCrsMatrix::nonconst_values_host_view_type;
    inds_view colIndicesView(colIndVec.data(), static_cast<size_t>(maxEntries));
    vals_view valuesView(valVec.data(), static_cast<size_t>(maxEntries));

    aDCRSMatrix_->getLocalRowCopy((LO)lidRow, colIndicesView, valuesView, numEntriesSizeT);

    numEntries = (int)numEntriesSizeT;

    // Copy data to output arrays
    // Note: The caller must manage memory for values and indices
    if (values && indices)
    {
      for (int k = 0; k < numEntries; ++k)
      {
        values[k] = valuesView(k);
        indices[k] = (int)colIndicesView(k);
      }
    }
    return 0;
  }
  return -1;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::getRowCopy
// Purpose       : Get a copy of a global row
// Special Notes : Uses TpetraCrsMatrix::getRowCopy on the assembled matrix.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
void TpetraBlockMatrix::getRowCopy(long long row, int length,
                                    int & numEntries, double * coeffs,
                                    long long * colIndices) const
{
  if (aDCRSMatrix_)
  {
    size_t numEntriesSizeT = 0;
    // Convert global row to local row ID
    LO lidRow = (LO)aDCRSMatrix_->getRowMap()->getLocalElement(row);
    if (lidRow == Teuchos::OrdinalTraits<LO>::invalid())
    {
      numEntries = 0;
      return;
    }

    // Use a large enough buffer for the row extraction
    int maxEntries = aDCRSMatrix_->getLocalMaxNumRowEntries();
    std::vector<int> colIndVec(maxEntries);
    std::vector<double> valVec(maxEntries);
    using inds_view = TpetraCrsMatrix::nonconst_local_inds_host_view_type;
    using vals_view = TpetraCrsMatrix::nonconst_values_host_view_type;
    inds_view colIndicesView(colIndVec.data(), static_cast<size_t>(maxEntries));
    vals_view valuesView(valVec.data(), static_cast<size_t>(maxEntries));

    aDCRSMatrix_->getLocalRowCopy(lidRow, colIndicesView, valuesView, numEntriesSizeT);
    numEntries = (int)numEntriesSizeT;

    // Copy data to output arrays (convert local indices to global)
    for (int k = 0; k < numEntries && k < length; ++k)
    {
      coeffs[k] = valuesView(k);
      colIndices[k] = (int)aDCRSMatrix_->getColMap()->getGlobalElement(colIndicesView(k));
    }
  }
  else
  {
    numEntries = 0;
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::putRow
// Purpose       : Replace entries in a global row
// Special Notes : Uses TpetraCrsMatrix::replaceGlobalValues on the
//                 assembled matrix.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
bool TpetraBlockMatrix::putRow(long long row, int length,
                                const double * coeffs, const long long * colIndices)
{
  if (aDCRSMatrix_)
  {
    // Convert long long column indices to GO for Tpetra API
    std::vector<GO> goColIndices(length);
    for (int k = 0; k < length; ++k)
    {
      goColIndices[k] = (GO)colIndices[k];
    }

    Teuchos::ArrayView<const GO> indicesView(goColIndices.data(), length);
    Teuchos::ArrayView<const Scalar> valuesView(coeffs, length);
    aDCRSMatrix_->replaceGlobalValues(row, indicesView, valuesView);
    return true;
  }
  return false;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::putLocalRow
// Purpose       : Sum into a local row
// Special Notes : Uses TpetraCrsMatrix::sumIntoGlobalValues on the
//                 assembled matrix.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
bool TpetraBlockMatrix::putLocalRow(int row, int length,
                                     const double * coeffs,
                                     const int * colIndices)
{
  if (aDCRSMatrix_)
  {
    // Convert int column indices to GO for Tpetra API
    std::vector<GO> goColIndices(length);
    for (int k = 0; k < length; ++k)
    {
      goColIndices[k] = (GO)colIndices[k];
    }

    Teuchos::ArrayView<const GO> indicesView(goColIndices.data(), length);
    Teuchos::ArrayView<const Scalar> valuesView(coeffs, length);
    aDCRSMatrix_->sumIntoGlobalValues((GO)row, indicesView, valuesView);
    return true;
  }
  return false;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::addIntoLocalRow
// Purpose       : Sum into a local row (same as putLocalRow)
// Special Notes : Uses TpetraCrsMatrix::sumIntoGlobalValues on the
//                 assembled matrix.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
bool TpetraBlockMatrix::addIntoLocalRow(int row, int length,
                                         const double * coeffs,
                                         const int * colIndices)
{
  if (aDCRSMatrix_)
  {
    // Convert int column indices to GO for Tpetra API
    std::vector<GO> goColIndices(length);
    for (int k = 0; k < length; ++k)
    {
      goColIndices[k] = (GO)colIndices[k];
    }

    Teuchos::ArrayView<const GO> indicesView(goColIndices.data(), length);
    Teuchos::ArrayView<const Scalar> valuesView(coeffs, length);
    aDCRSMatrix_->sumIntoGlobalValues((GO)row, indicesView, valuesView);
    return true;
  }
  return false;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::getLocalRowCopy
// Purpose       : Get a copy of a local row
// Special Notes : Uses TpetraCrsMatrix::getRowCopy on the assembled matrix.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
void TpetraBlockMatrix::getLocalRowCopy(int row, int length,
                                         int & numEntries, double * coeffs,
                                         int * colIndices) const
{
  if (aDCRSMatrix_)
  {
    size_t numEntriesSizeT = 0;
    // Use a large enough buffer for the row extraction
    int maxEntries = aDCRSMatrix_->getLocalMaxNumRowEntries();
    std::vector<int> colIndVec(maxEntries);
    std::vector<double> valVec(maxEntries);
    using inds_view = TpetraCrsMatrix::nonconst_local_inds_host_view_type;
    using vals_view = TpetraCrsMatrix::nonconst_values_host_view_type;
    inds_view colIndicesView(colIndVec.data(), static_cast<size_t>(maxEntries));
    vals_view valuesView(valVec.data(), static_cast<size_t>(maxEntries));

    aDCRSMatrix_->getLocalRowCopy((LO)row, colIndicesView, valuesView, numEntriesSizeT);
    numEntries = (int)numEntriesSizeT;

    // Copy data to output arrays
    for (int k = 0; k < numEntries && k < length; ++k)
    {
      coeffs[k] = valuesView(k);
      colIndices[k] = (int)colIndicesView(k);
    }
  }
  else
  {
    numEntries = 0;
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::getColMap
// Purpose       : Get the column map for this matrix
// Special Notes : Returns the domain map of the assembled TpetraCrsMatrix,
//                 which corresponds to the column distribution.
// Scope         : Public
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
const Parallel::ParMap* TpetraBlockMatrix::getColMap(
  const Parallel::Communicator& comm) const
{
  if (aDCRSMatrix_)
  {
    Teuchos::RCP<const TpetraMap> domainMap = aDCRSMatrix_->getDomainMap();
    aColMap_ = new Parallel::TpetraParMap(domainMap, comm);
    return aColMap_;
  }
  return 0;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMatrix::processError
// Purpose       : Handle errors from internal operations
// Special Notes : Reports non-zero return values as developer fatal errors.
// Scope         : Private
// Creator       : Trilinos 17.x Migration
// Creation Date : 2026
//-----------------------------------------------------------------------------
void TpetraBlockMatrix::processError(const std::string& methodMsg, int error) const
{
  switch (error)
  {
    case 0:
      break;
    default:
      Xyce::Report::DevelFatal0().in(methodMsg.c_str())
        << "Function returned with an error.";
  }
}

} // namespace Linear
} // namespace Xyce
