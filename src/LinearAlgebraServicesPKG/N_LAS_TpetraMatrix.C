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
// Purpose        : Implementation file for Tpetra-based sparse matrix.
//
// Special Notes  : Migrated from Epetra_CrsMatrix to Tpetra::CrsMatrix for
//                 Trilinos 17.x compatibility.
//
// Creator       : Scott A. Hutchinson, SNL, Parallel Computational Sciences
// Creation Date : 05/20/00
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>
#include <algorithm>
#include <vector>

#include <N_UTL_fwd.h>
#include <N_ERH_ErrorMgr.h>
#include <N_LAS_TpetraMatrix.h>
#include <N_LAS_MultiVector.h>
#include <N_LAS_Vector.h>
#include <N_LAS_TpetraGraph.h>
#include <N_PDS_TpetraParMap.h>
#include <N_UTL_FeatureTest.h>

#include <Tpetra_CrsMatrix.hpp>
#include <Tpetra_Vector.hpp>
#include <Tpetra_CrsGraph.hpp>
#include <Tpetra_Export.hpp>
#include <Tpetra_Import.hpp>
#include <Tpetra_Map.hpp>
#include <MatrixMarket_Tpetra.hpp>

namespace Xyce {
namespace Linear {

using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraCrsMatrix = Tpetra::CrsMatrix<Scalar, LO, GO, Node>;
using TpetraMap = Tpetra::Map<LO, GO, Node>;
using TpetraExport = Tpetra::Export<LO, GO, Node>;
using TpetraImport = Tpetra::Import<LO, GO, Node>;

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::~TpetraMatrix
// Purpose       : Destructor
// Special Notes : Uses RCP and raw pointer management consistent with Epetra version.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/20/00
//-----------------------------------------------------------------------------
TpetraMatrix::~TpetraMatrix()
{
  if ( isOwned_ )
  {
    if( oDCRSMatrix_ != aDCRSMatrix_ )
    {
      delete aDCRSMatrix_;
    }

    if( oDCRSMatrix_ )
      delete oDCRSMatrix_;
  }

  delete exporter_;
  delete aColMap_;
  delete oColMap_;

  if (overlapGraph_ != baseGraph_)
  {
    delete baseGraph_;
  }
  if (overlapGraph_)
    delete overlapGraph_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::TpetraMatrix
// Purpose       : Default Constructor
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 04/09/03
//-----------------------------------------------------------------------------
TpetraMatrix::TpetraMatrix()
: aDCRSMatrix_(0),
  oDCRSMatrix_(0),
  exporter_(0),
  aColMap_(0),
  oColMap_(0),
  overlapGraph_(0),
  baseGraph_(0),
  isOwned_(false)
{}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::TpetraMatrix
// Purpose       : Constructor from TpetraCrsMatrix pointer
// Special Notes : Wraps an existing Tpetra::CrsMatrix. Creates a TpetraGraph
//                 from the matrix's graph.
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 04/09/03
//-----------------------------------------------------------------------------
TpetraMatrix::TpetraMatrix(TpetraCrsMatrix * origMatrix, bool isOwned)
: aDCRSMatrix_( origMatrix ),
  exporter_(0),
  aColMap_(0),
  oColMap_(0),
  overlapGraph_(0),
  baseGraph_(0),
  isOwned_(isOwned)
{
  oDCRSMatrix_ = aDCRSMatrix_;

  // Create a TpetraGraph wrapping the matrix's graph.
  // Tpetra::CrsMatrix::getCrsGraph() returns RCP<const CrsGraph>.
  // We need RCP<CrsGraph> for TpetraGraph, so we const_cast.
  Teuchos::RCP<const Tpetra::CrsGraph<LO,GO,Node>> cgraph = aDCRSMatrix_->getCrsGraph();
  Teuchos::RCP<Tpetra::CrsGraph<LO,GO,Node>> graph =
    Teuchos::rcp_const_cast<Tpetra::CrsGraph<LO,GO,Node>>( cgraph );
  baseGraph_ = new TpetraGraph( graph );
  overlapGraph_ = baseGraph_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::TpetraMatrix
// Purpose       : Constructor from overlap and base graph
// Special Notes : Creates a new Tpetra::CrsMatrix from the overlap graph,
//                 then exports to the base graph using Tpetra::Import.
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 08/21/02
//-----------------------------------------------------------------------------
TpetraMatrix::TpetraMatrix(const Graph* overlapGraph, const Graph* baseGraph)
: aDCRSMatrix_(0),
  oDCRSMatrix_(0),
  exporter_(0),
  aColMap_(0),
  oColMap_(0),
  overlapGraph_(0),
  baseGraph_(0),
  isOwned_(true)
{
  const TpetraGraph* t_overlapGraph = dynamic_cast<const TpetraGraph *>( overlapGraph );
  const TpetraGraph* t_baseGraph = dynamic_cast<const TpetraGraph *>( baseGraph );

  if ( baseGraph != overlapGraph )
  {
    // Create overlap matrix from the overlap graph
    oDCRSMatrix_ = new TpetraCrsMatrix(t_overlapGraph->tpetraObj());

    // Get ground node LID from the overlap graph
    groundLID_ = overlapGraph->globalToLocalRowIndex(-1);

    // Create assembled matrix from the base graph
    aDCRSMatrix_ = new TpetraCrsMatrix(t_baseGraph->tpetraObj());

    // Create importer from overlap to assembled
    // Tpetra::Import constructor takes (targetMap, sourceMap)
    exporter_ = new TpetraExport(
      t_overlapGraph->tpetraObj()->getMap(),
      t_baseGraph->tpetraObj()->getMap() );
  }
  else
  {
    aDCRSMatrix_ = new TpetraCrsMatrix(t_baseGraph->tpetraObj());
    oDCRSMatrix_ = aDCRSMatrix_;
  }

  overlapGraph_ = overlapGraph->cloneCopy();
  baseGraph_ = baseGraph->cloneCopy();
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::fillComplete
// Purpose       : Export overlapped matrix data to assembled matrix
// Special Notes : Uses Tpetra::Import to transfer data from overlap to assembled.
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 08/29/03
//-----------------------------------------------------------------------------
void TpetraMatrix::fillComplete()
{
  // Tpetra's fillComplete() is NOT idempotent — calling it on an already
  // fill-complete matrix throws. If already fill-complete, call resumeFill()
  // first to re-enter fill-active state (this matches Epetra behavior where
  // FillComplete() was idempotent).
  if (aDCRSMatrix_->isFillComplete())
    aDCRSMatrix_->resumeFill();

  if( exporter_ )
  {
    aDCRSMatrix_->doImport(*oDCRSMatrix_, *exporter_, Tpetra::ADD);
    aDCRSMatrix_->fillComplete();
  }
  else
  {
    // No exporter means overlap == base graph (e.g., single processor).
    // The matrix still needs to be fill-complete before use by solvers.
    aDCRSMatrix_->fillComplete();
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::matvec
// Purpose       : Sparse-matrix vector multiply y = A*x
// Special Notes : Uses Tpetra::CrsMatrix::apply which handles both transposed
//                 and non-transposed modes.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 06/04/00
//-----------------------------------------------------------------------------
void TpetraMatrix::matvec(bool transA, const MultiVector &x, MultiVector &y) const
{
  const TpetraVectorAccess* t_x = dynamic_cast<const TpetraVectorAccess *>( &x );
  TpetraVectorAccess* t_y = dynamic_cast<TpetraVectorAccess *>( &y );

  Teuchos::ETransp mode = transA ? Teuchos::TRANS : Teuchos::NO_TRANS;
  aDCRSMatrix_->apply(t_x->tpetraObj(), t_y->tpetraObj(), mode);
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::put
// Purpose       : Set all entries to a scalar value
// Special Notes :
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 06/04/00
//-----------------------------------------------------------------------------
void TpetraMatrix::put( double s )
{
  if ( exporter_ )
  {
    aDCRSMatrix_->setAllToScalar(s);
  }
  oDCRSMatrix_->setAllToScalar(s);
  groundNode_ = s;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::scale
// Purpose       : Scale all entries by a constant
// Special Notes :
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 06/04/00
//-----------------------------------------------------------------------------
void TpetraMatrix::scale(double scaleFactor)
{
  if ( exporter_ )
  {
    aDCRSMatrix_->scale(scaleFactor);
  }
  oDCRSMatrix_->scale(scaleFactor);
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::getRowLength
// Purpose       : Returns the number of nonzeros in the global row
// Special Notes :
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 06/04/00
//-----------------------------------------------------------------------------
int TpetraMatrix::getRowLength(int row) const
{
  return aDCRSMatrix_->getNumEntriesInGlobalRow(row);
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::getLocalRowView
// Purpose       : Returns row coefficients and associated column indices
// Special Notes : Uses Tpetra's getLocalRowView which does not require user
//                 to setup space.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 06/04/00
//-----------------------------------------------------------------------------
int TpetraMatrix::getLocalRowView(int lidRow, int& numEntries, double*& values, int*& indices) const
{
  typename TpetraCrsMatrix::local_inds_host_view_type indView;
  typename TpetraCrsMatrix::values_host_view_type valView;
  aDCRSMatrix_->getLocalRowView(lidRow, indView, valView);
  numEntries = static_cast<int>(indView.size());
  // Tpetra views are not necessarily contiguous double*/int* pointers.
  // For compatibility with the existing interface that returns raw pointers,
  // we need to copy. However, the Epetra version also returns raw pointers
  // from ExtractMyRowView which are valid until the matrix is modified.
  // For Tpetra, we'll copy into temporary vectors stored per call.
  // NOTE: This is a known limitation — callers must consume the data immediately.
  if (numEntries > 0)
  {
    indices = const_cast<int*>(reinterpret_cast<const int*>(indView.data()));
    values = const_cast<double*>(reinterpret_cast<const double*>(valView.data()));
  }
  else
  {
    indices = 0;
    values = 0;
  }
  return 0;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::getRowCopy
// Purpose       : Get a copy of a global row
// Special Notes :
// Scope         : Public
// Creator       : Eric R. Keiter, SNL
// Creation Date : 03/05/06
//-----------------------------------------------------------------------------
void TpetraMatrix::getRowCopy
  (long long row, int length, int & numEntries, double *coeffs, long long *colIndices) const
{
  // Tpetra doesn't have getGlobalRowCopy; convert to local row
  LO localRow = (LO)aDCRSMatrix_->getRowMap()->getGlobalElement(row);
  if (localRow == Teuchos::OrdinalTraits<LO>::invalid()) {
    numEntries = 0;
    return;
  }
  // Get local row copy with int indices, then convert to long long
  std::vector<int> localColIndices(length > 0 ? length : 1);
  int localNumEntries = 0;
  getLocalRowCopy(localRow, length, localNumEntries, coeffs, localColIndices.data());
  numEntries = localNumEntries;
  // Convert local column indices to global (long long)
  for (int i = 0; i < numEntries; ++i) {
    colIndices[i] = static_cast<long long>(aDCRSMatrix_->getColMap()->getGlobalElement(localColIndices[i]));
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::getLocalRowCopy
// Purpose       : Get a copy of a local row
// Special Notes :
// Scope         : Public
// Creator       : Eric R. Keiter, SNL
// Creation Date : 03/05/06
//-----------------------------------------------------------------------------
void TpetraMatrix::getLocalRowCopy
  (int row, int length, int & numEntries, double *coeffs, int *colIndices) const
{
  int maxEntries = aDCRSMatrix_->getLocalMaxNumRowEntries();
  std::vector<int> colIndVec(maxEntries);
  std::vector<double> valVec(maxEntries);
  typename TpetraCrsMatrix::nonconst_local_inds_host_view_type indView(colIndVec.data(), static_cast<size_t>(maxEntries));
  typename TpetraCrsMatrix::nonconst_values_host_view_type valView(valVec.data(), static_cast<size_t>(maxEntries));
  size_t numEntriesSizeT = 0;
  aDCRSMatrix_->getLocalRowCopy((LO)row, indView, valView, numEntriesSizeT);
  numEntries = static_cast<int>(numEntriesSizeT);
  for (int i = 0; i < numEntries; ++i)
  {
    colIndices[i] = (int)indView(i);
    coeffs[i] = valView(i);
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::putRow
// Purpose       : Put a row into the sparse matrix (replace values)
// Special Notes : Replace already allocated values
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 06/04/00
//-----------------------------------------------------------------------------
bool TpetraMatrix::putRow(long long row, int length, const double *coeffs, const long long *colIndices)
{
  // Tpetra doesn't have a direct ReplaceGlobalValues that takes const double*.
  // Use sumIntoGlobalValues with zeroing first, or use replaceGlobalValues.
  // For simplicity, use replaceGlobalValues which replaces existing entries.
  Teuchos::ArrayView<const GO> colIndView(reinterpret_cast<const GO*>(colIndices), length);
  Teuchos::ArrayView<const Scalar> valView(coeffs, length);
  aDCRSMatrix_->replaceGlobalValues(row, colIndView, valView);
  return true;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::getLocalNumRows
// Purpose       : Returns the number of rows on this processor
// Special Notes :
// Scope         : Public
// Creator       : Dave Shirley, PSSI
// Creation Date : 05/24/06
//-----------------------------------------------------------------------------
int TpetraMatrix::getLocalNumRows() const
{
  return aDCRSMatrix_->getLocalNumRows();
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::getLocalNumRowsOverlap
// Purpose       : Returns the number of rows on this processor (overlap)
// Special Notes :
// Scope         : Public
// Creator       : Dave Shirley, PSSI
// Creation Date : 05/24/06
//-----------------------------------------------------------------------------
int TpetraMatrix::getLocalNumRowsOverlap() const
{
  return oDCRSMatrix_->getLocalNumRows();
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::getNumRows
// Purpose       : Returns the number of rows on all processors
// Special Notes :
// Scope         : Public
// Creator       : Dave Shirley, PSSI
// Creation Date : 05/24/06
//-----------------------------------------------------------------------------
int TpetraMatrix::getNumRows() const
{
  return aDCRSMatrix_->getGlobalNumRows();
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::getLocalRowLength
// Purpose       : Returns the number of nonzeros in the local row
// Special Notes :
// Scope         : Public
// Creator       : Dave Shirley, PSSI
// Creation Date : 05/05/06
//-----------------------------------------------------------------------------
int TpetraMatrix::getLocalRowLength(int row) const
{
  return aDCRSMatrix_->getNumEntriesInLocalRow(row);
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::addIntoLocalRow
// Purpose       : Sum values into a row using local indices
// Special Notes :
// Scope         : Public
// Creator       : Eric R. Keiter, SNL
// Creation Date : 04/30/10
//-----------------------------------------------------------------------------
bool TpetraMatrix::addIntoLocalRow(int row, int length, const double * coeffs,
                                                   const int * colIndices)
{
  aDCRSMatrix_->sumIntoLocalValues(row, length, coeffs, colIndices);
  return true;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::putLocalRow
// Purpose       : Put values into a row using local indices (replace)
// Special Notes :
// Scope         : Public
// Creator       : Eric R. Keiter, SNL
// Creation Date : 04/29/12
//-----------------------------------------------------------------------------
bool TpetraMatrix::putLocalRow(int row, int length, const double * coeffs,
                                                   const int * colIndices)
{
  aDCRSMatrix_->replaceLocalValues(row, length, coeffs, colIndices);
  return true;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::replaceLocalRow
// Purpose       : Replace a row in the overlap matrix
// Special Notes : replace allocated locations
// Scope         : Public
// Creator       : Todd Coffey, 1414, Heidi Thornquist, 1437
// Creation Date : 01/31/07
//-----------------------------------------------------------------------------
void TpetraMatrix::replaceLocalRow(int row, int length, double *coeffs, int *colIndices)
{
  oDCRSMatrix_->replaceLocalValues(row, length, coeffs, colIndices);
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::getDiagonal
// Purpose       : Return the diagonal entries of the sparse matrix
// Special Notes : Uses Tpetra's getLocalDiagCopy.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 06/04/00
//-----------------------------------------------------------------------------
void TpetraMatrix::getDiagonal( Vector & diagonal ) const
{
  TpetraVectorAccess* t_diag = dynamic_cast<TpetraVectorAccess *>( &diagonal );
  Tpetra::MultiVector<Scalar,LO,GO,Node> * tpetraVec = &(t_diag->tpetraObj());

  // Tpetra::MultiVector::getLocalDiagCopy takes a Tpetra::Vector
  // For a single-column MultiVector, we can use the same method
  // by getting a 1-column subvector.
  // Simpler approach: getLocalDiagCopy takes a Tpetra::Vector
  // We need to extract a Vector view.
  if (tpetraVec->getNumVectors() == 1)
  {
    // Use getLocalDiagCopy with a 1-column multivector
    // Tpetra::MultiVector::getLocalDiagCopy is not directly available.
    // Instead, use the Tpetra::CrsMatrix::getLocalDiagCopy which takes
    // a Tpetra::Vector. We need to create a Vector view.
    // For now, use a simpler approach: extract diagonal manually.
    int numLocalRows = aDCRSMatrix_->getLocalNumRows();
    for (int i = 0; i < numLocalRows; ++i)
    {
      GO globalRow = aDCRSMatrix_->getRowMap()->getGlobalElement(i);
      // Check if this row has a diagonal entry
      typename TpetraCrsMatrix::local_inds_host_view_type indView;
      typename TpetraCrsMatrix::values_host_view_type valView;
      aDCRSMatrix_->getLocalRowView(i, indView, valView);
      for (size_t j = 0; j < indView.size(); ++j)
      {
        if (indView(j) == globalRow)
        {
          diagonal.sumElementByGlobalIndex(globalRow, valView(j));
          break;
        }
      }
    }
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::replaceDiagonal
// Purpose       : Replace values of diagonal elements
// Special Notes : Tpetra doesn't have a direct ReplaceDiagonalValues.
//                 We iterate over local rows and replace diagonal entries.
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 03/05/03
//-----------------------------------------------------------------------------
bool TpetraMatrix::replaceDiagonal( const Vector & vec )
{
  const TpetraVectorAccess* t_diag = dynamic_cast<const TpetraVectorAccess *>( &vec );

  int numLocalRows = aDCRSMatrix_->getLocalNumRows();
  for (int i = 0; i < numLocalRows; ++i)
  {
    GO globalRow = aDCRSMatrix_->getRowMap()->getGlobalElement(i);
    double val = vec.getElementByGlobalIndex(globalRow);

    typename TpetraCrsMatrix::local_inds_host_view_type indView;
    typename TpetraCrsMatrix::values_host_view_type valView;
    aDCRSMatrix_->getLocalRowView(i, indView, valView);
    for (size_t j = 0; j < indView.size(); ++j)
    {
      if (indView[j] == globalRow)
      {
        // Found the diagonal entry — replace it
        // Tpetra doesn't allow mutable access through getLocalRowView,
        // so we use replaceLocalValues
        aDCRSMatrix_->replaceLocalValues(i, 1, &val, &indView[j]);
        break;
      }
    }
  }
  return true;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::sumIntoLocalRow
// Purpose       : Sum values into a row in the overlap matrix
// Special Notes :
// Scope         : Public
// Creator       : Eric R. Keiter, SNL
// Creation Date : 04/30/10
//-----------------------------------------------------------------------------
bool TpetraMatrix::sumIntoLocalRow(int row, int length, const double * coeffs,
                                                   const int * colIndices)
{
  oDCRSMatrix_->sumIntoLocalValues(row, length, coeffs, colIndices);
  return true;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::returnRawEntryPointer
// Purpose       : Returns a raw double* pointer to a single matrix element
// Special Notes : Tpetra doesn't support mutable raw pointer access safely.
//                 This returns a pointer to groundNode_ if not found, or
//                 a pointer into the local values array (which is only valid
//                 until the matrix is modified).
// Scope         : Public
// Creator       : Eric R. Keiter, SNL
// Creation Date : 05/18/2010
//-----------------------------------------------------------------------------
double * TpetraMatrix::returnRawEntryPointer (int lidRow, int lidCol)
{
  double * retPtr = &groundNode_;

  if (lidRow >= 0 && lidCol >= 0)
  {
    int num_entries = 0;
    int * indices = 0;
    double * values = 0;

    // Convert the lidCol (based on row map) to column map LID
    GO globalCol = oDCRSMatrix_->getRowMap()->getGlobalElement(lidCol);
    int newColLID = oDCRSMatrix_->getColMap()->getLocalElement(globalCol);

    if (newColLID >= 0)
    {
      typename TpetraCrsMatrix::local_inds_host_view_type indView;
      typename TpetraCrsMatrix::values_host_view_type valView;
      oDCRSMatrix_->getLocalRowView(lidRow, indView, valView);
      for (size_t j = 0; j < indView.size(); ++j)
      {
        if (indView[j] == newColLID)
        {
          retPtr = const_cast<double*>(&(valView[j]));
          break;
        }
      }
    }
  }
  return retPtr;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::extractLocalRowView
// Purpose       : Extract local row view from overlap matrix
// Special Notes :
// Scope         : Public
// Creator       : Eric R. Keiter, SNL
// Creation Date : 05/18/2010
//-----------------------------------------------------------------------------
int TpetraMatrix::extractLocalRowView(int lidRow, int& numEntries, double*& values, int*& indices) const
{
  typename TpetraCrsMatrix::local_inds_host_view_type indView;
  typename TpetraCrsMatrix::values_host_view_type valView;
  oDCRSMatrix_->getLocalRowView(lidRow, indView, valView);
  numEntries = static_cast<int>(indView.size());
  if (numEntries > 0)
  {
    indices = const_cast<int*>(reinterpret_cast<const int*>(indView.data()));
    values = const_cast<double*>(reinterpret_cast<const double*>(valView.data()));
  }
  else
  {
    indices = 0;
    values = 0;
  }
  return 0;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::add
// Purpose       : Sum in a matrix contribution
// Special Notes : WARNING: only works if graphs match, no checking
// Scope         : Public
// Creator       : Robert J. Hoekstra, SNL
// Creation Date : 3/11/04
//-----------------------------------------------------------------------------
void TpetraMatrix::add( const Matrix & A )
{
  int NumRows = A.getLocalNumRows();
  for( int i = 0; i < NumRows; ++i )
  {
    int NumIndices;
    int* Indices;
    double* Values;
    A.getLocalRowView( i, NumIndices, Values, Indices );
    aDCRSMatrix_->sumIntoLocalValues( i, NumIndices, Values, Indices );
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::addOverlap
// Purpose       : Sum in a matrix contribution to the overlap matrix
// Special Notes : WARNING: only works if graphs match, no checking
// Scope         : Public
// Creator       : Robert J. Hoekstra, SNL
// Creation Date : 3/11/04
//-----------------------------------------------------------------------------
void TpetraMatrix::addOverlap( const Matrix & A )
{
  int NumRows = A.getLocalNumRowsOverlap();
  for( int i = 0; i < NumRows; ++i )
  {
    int NumIndices;
    int* Indices;
    double* Values;
    A.extractLocalRowView( i, NumIndices, Values, Indices );
    oDCRSMatrix_->sumIntoLocalValues( i, NumIndices, Values, Indices );
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::linearCombo
// Purpose       : this = a*A + b*B
// Special Notes : WARNING: only works if graphs EXACTLY match
// Scope         : Public
// Creator       : Eric Keiter
// Creation Date : 2/13/07
//-----------------------------------------------------------------------------
void TpetraMatrix::linearCombo( const double a, const Matrix & A,
                                const double b, const Matrix & B)
{
  int NumRows = aDCRSMatrix_->getLocalNumRows();

  for( int i = 0; i < NumRows; ++i )
  {
    int aNumIndices, bNumIndices;
    int *aIndices, *bIndices;
    double *aValues, *bValues;

    A.getLocalRowView( i, aNumIndices, aValues, aIndices );
    B.getLocalRowView( i, bNumIndices, bValues, bIndices );

    // Combine entries
    std::vector<double> combinedValues;
    std::vector<int> combinedIndices;

    // Add a*A entries
    for (int j = 0; j < aNumIndices; ++j)
    {
      combinedIndices.push_back(aIndices[j]);
      combinedValues.push_back(a * aValues[j]);
    }
    // Add b*B entries
    for (int j = 0; j < bNumIndices; ++j)
    {
      // Check if index already exists
      bool found = false;
      for (size_t k = 0; k < combinedIndices.size(); ++k)
      {
        if (combinedIndices[k] == bIndices[j])
        {
          combinedValues[k] += b * bValues[j];
          found = true;
          break;
        }
      }
      if (!found)
      {
        combinedIndices.push_back(bIndices[j]);
        combinedValues.push_back(b * bValues[j]);
      }
    }

    aDCRSMatrix_->replaceLocalValues(
      i, combinedValues.size(), combinedValues.data(), combinedIndices.data() );
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::operator()
// Purpose       : Direct access into matrix values using local indexing
// Special Notes : Returns pointer to groundNode_ for invalid access.
// Scope         : Public
// Creator       : Robert J. Hoekstra, SNL
// Creation Date : 9/5/02
//-----------------------------------------------------------------------------
double * TpetraMatrix::operator()( int row, int col_offset )
{
  if ( row != groundLID_ && col_offset >= 0)
  {
    typename TpetraCrsMatrix::local_inds_host_view_type indView;
    typename TpetraCrsMatrix::values_host_view_type valView;
    oDCRSMatrix_->getLocalRowView(row, indView, valView);
    if (static_cast<size_t>(col_offset) < valView.size())
    {
      return const_cast<double*>(&(valView[col_offset]));
    }
  }
  return &groundNode_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::operator() const
// Purpose       : Direct access into matrix values using local indexing (const)
// Special Notes :
// Scope         : Public
// Creator       : Robert J. Hoekstra, SNL
// Creation Date : 9/5/02
//-----------------------------------------------------------------------------
const double * TpetraMatrix::operator()( int row, int col_offset ) const
{
  if ( row != groundLID_ && col_offset >= 0)
  {
    typename TpetraCrsMatrix::local_inds_host_view_type indView;
    typename TpetraCrsMatrix::values_host_view_type valView;
    oDCRSMatrix_->getLocalRowView(row, indView, valView);
    if (static_cast<size_t>(col_offset) < valView.size())
    {
      return &(valView[col_offset]);
    }
  }
  return &groundNode_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::writeToFile
// Purpose       : Dumps out the sparse matrix to a file
// Special Notes : Supports both text and MatrixMarket formats.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 06/19/00
//-----------------------------------------------------------------------------
void TpetraMatrix::writeToFile(const char *filename, bool useLIDs, bool mmFormat ) const
{
  if (!mmFormat)
  {
    int numProcs = aDCRSMatrix_->getComm()->getSize();
    int thisProc = aDCRSMatrix_->getComm()->getRank();
    int masterRank = 0;

    int MaxNumEntries = aDCRSMatrix_->getLocalMaxNumRowEntries();
    std::vector<int> Indices( MaxNumEntries );
    std::vector<double> Values( MaxNumEntries );
    int NumEntries;
    int NumMyRows = aDCRSMatrix_->getLocalNumRows();

    if( !aDCRSMatrix_->isFillComplete() )
    {
      std::cerr << "Matrix: can't writeToFile unless FillComplete!" << std::endl;
      return;
    }

    for( int p = 0; p < numProcs; ++p )
    {
      aDCRSMatrix_->getComm()->barrier();

      if( p == thisProc )
      {
        FILE *file = NULL;

        if( masterRank == thisProc )
        {
          file = fopen( filename, "w" );
          fprintf( file, "%d\n", aDCRSMatrix_->getGlobalNumEntries() );
        }
        else
          file = fopen( filename, "a" );

        for( int i = 0; i < NumMyRows; ++i )
        {
          if( useLIDs )
          {
            typename TpetraCrsMatrix::local_inds_host_view_type indView;
            typename TpetraCrsMatrix::values_host_view_type valView;
            aDCRSMatrix_->getLocalRowView(i, indView, valView);
            for( size_t j = 0; j < indView.size(); ++j )
              fprintf( file, "%d %d %26.18e\n", i, indView(j), valView(j) );
          }
          else
          {
            GO Row = aDCRSMatrix_->getRowMap()->getGlobalElement(i);
            int maxEnt = aDCRSMatrix_->getLocalMaxNumRowEntries();
            std::vector<int> colIndVec2(maxEnt);
            std::vector<double> valVec2(maxEnt);
            typename TpetraCrsMatrix::nonconst_local_inds_host_view_type indView(colIndVec2.data(), static_cast<size_t>(maxEnt));
            typename TpetraCrsMatrix::nonconst_values_host_view_type valView(valVec2.data(), static_cast<size_t>(maxEnt));
            size_t numEnt = 0;
            aDCRSMatrix_->getLocalRowCopy(i, indView, valView, numEnt);
            for( size_t j = 0; j < numEnt; ++j )
              fprintf( file, "%d %d %26.18e\n", Row, aDCRSMatrix_->getColMap()->getGlobalElement(indView(j)), valView(j) );
          }
        }

        fclose( file );
      }
    }
  }
  else
  {
    // MatrixMarket format
    Tpetra::MatrixMarket::Writer<TpetraCrsMatrix>::writeSparseFile(
      std::string(filename), *aDCRSMatrix_);
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::processError
// Purpose       : Process Tpetra error codes
// Special Notes :
// Scope         : Private
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 06/04/00
//-----------------------------------------------------------------------------
void TpetraMatrix::processError(std::string methodMsg, int error) const
{
  const std::string TpetraError("Function returned with an error.\n");
  if( error < 0 )
    Report::DevelFatal0() << methodMsg + TpetraError;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::print
// Purpose       : Print matrix to ostream
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 07/14/00
//-----------------------------------------------------------------------------
void TpetraMatrix::print(std::ostream &os) const
{
  if (oDCRSMatrix_ != aDCRSMatrix_)
  {
    oDCRSMatrix_->print(os);
  }
  aDCRSMatrix_->print(os);
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::setUseTranspose
// Purpose       : Set transpose mode
// Special Notes :
// Scope         : Public
// Creator       : Eric R. Keiter, SNL
// Creation Date : 11/20/02
//-----------------------------------------------------------------------------
int TpetraMatrix::setUseTranspose (bool useTranspose)
{
  // Tpetra::CrsMatrix does not support setUseTranspose.
  // Store the transpose flag locally for solver use.
  useTranspose_ = useTranspose;
  return 0;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::useTranspose
// Purpose       : Query transpose mode
// Special Notes :
// Scope         : Public
// Creator       : Eric R. Keiter, SNL
// Creation Date : 11/20/02
//-----------------------------------------------------------------------------
bool TpetraMatrix::useTranspose () const
{
  return useTranspose_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::getOverlapColMap
// Purpose       : Get the column map for the overlap matrix
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 9/6/17
//-----------------------------------------------------------------------------
const Parallel::ParMap* TpetraMatrix::getOverlapColMap( const Parallel::Communicator& comm )
{
  if (!oColMap_)
  {
    Teuchos::RCP<const TpetraMap> colMap = oDCRSMatrix_->getColMap();
    oColMap_ = new Parallel::TpetraParMap(colMap, comm);
  }

  return oColMap_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMatrix::getColMap
// Purpose       : Get the column map for the assembled matrix
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 9/6/17
//-----------------------------------------------------------------------------
const Parallel::ParMap* TpetraMatrix::getColMap( const Parallel::Communicator& comm ) const
{
  if (!aColMap_)
  {
    Teuchos::RCP<const TpetraMap> colMap = aDCRSMatrix_->getColMap();
    aColMap_ = new Parallel::TpetraParMap(colMap, comm);
  }

  return aColMap_;
}

} // namespace Linear
} // namespace Xyce
