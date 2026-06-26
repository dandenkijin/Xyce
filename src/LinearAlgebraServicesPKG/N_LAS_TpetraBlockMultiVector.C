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
// Purpose        : Implementation file for Tpetra-based block multi-vector
//                  type. Wraps a Tpetra::MultiVector with numBlocks blocks,
//                  where each block is a sub-view of columns.
//
// Special Notes  : Migrated from Epetra::BlockVector to Tpetra::MultiVector
//                 for Trilinos 17.x compatibility.
//
// Creator       : Heidi Thornquist, SNL, Electrical Systems Modeling
// Creation Date : 06/22/11
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>
#include <N_LAS_TpetraBlockMultiVector.h>
#include <N_LAS_TpetraMultiVector.h>
#include <N_LAS_TpetraVector.h>
#include <N_PDS_ParMap.h>
#include <N_PDS_Comm.h>
#include <N_PDS_Serial.h>
#include <N_PDS_MPI.h>
#include <N_PDS_TpetraParMap.h>
#include <N_UTL_FeatureTest.h>
#include <N_ERH_ErrorMgr.h>

#include <Tpetra_MultiVector.hpp>
#include <Tpetra_Vector.hpp>
#include <MatrixMarket_Tpetra.hpp>

#include <sstream>

namespace Xyce {
namespace Linear {

using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraMultiVector = Tpetra::MultiVector<Scalar, LO, GO, Node>;
using TpetraMap = Tpetra::Map<LO, GO, Node>;
using TpetraCrsMatrix = Tpetra::CrsMatrix<Scalar, LO, GO, Node>;

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::TpetraBlockMultiVector
// Purpose       : Constructor with number of blocks, vectors, and maps
// Special Notes : Creates a Tpetra::MultiVector with numVectors columns,
//                 partitioned into numBlocks blocks. Each block is a sub-view.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
TpetraBlockMultiVector::TpetraBlockMultiVector(
  int numBlocks,
  int numVectors,
  const Teuchos::RCP<const Parallel::ParMap> & globalMap,
  const Teuchos::RCP<const Parallel::ParMap> & subBlockMap)
  : parallelMap_(globalMap.get()),
    vecOwned_(true),
    mapOwned_(false),
    groundNode_(0.0),
    blocksViewGlobalVec_(false),
    globalBlockSize_(0),
    localBlockSize_(0),
    numBlocks_(numBlocks),
    startBlock_(0),
    endBlock_(numBlocks - 1),
    subBlockMap_(subBlockMap)
{
  pdsComm_ = Teuchos::rcp( &globalMap->pdsComm(), false );

  globalBlockSize_ = globalMap->numGlobalEntities();
  localBlockSize_ = globalMap->numLocalEntities();

  const Parallel::TpetraParMap& t_map = dynamic_cast<const Parallel::TpetraParMap&>( *globalMap );
  aMultiVector_ = new TpetraMultiVector( t_map.tpetraMap(), static_cast<size_t>(numVectors) );

  // Create sub-vector views for each block.
  // Each block is a sub-view of columns [startCol, startCol+numCols] of aMultiVector_.
  int colsPerBlock = numVectors / numBlocks;
  for (int i = 0; i < numBlocks; ++i)
  {
    int startCol = i * colsPerBlock;
    int numCols = (i == numBlocks - 1) ? (numVectors - startCol) : colsPerBlock;

    // Create a sub-view using Tpetra's expert constructor with whichVectors.
    // Build the array of column indices for this block.
    size_t colCount = static_cast<size_t>(numCols);
    Teuchos::Array<size_t> whichVectors(colCount);
    for (size_t k = 0; k < colCount; ++k)
      whichVectors[k] = static_cast<size_t>(startCol) + k;

    // Use getWrappedDualView() to get the underlying DualView, then create
    // a new MultiVector that views just the columns in whichVectors.
    TpetraMultiVector *subMV = new TpetraMultiVector(
      aMultiVector_->getMap(),
      aMultiVector_->getWrappedDualView(),
      whichVectors);
    blocks_.push_back( Teuchos::rcp( new TpetraMultiVecImpl( subMV, true ) ) );
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::~TpetraBlockMultiVector
// Purpose       : Destructor
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
TpetraBlockMultiVector::~TpetraBlockMultiVector()
{
  if (vecOwned_)
  {
    delete aMultiVector_;
  }
  if (mapOwned_)
  {
    delete parallelMap_; parallelMap_ = 0;
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::operator= (BlockMultiVector)
// Purpose       : Assignment from another BlockMultiVector
// Special Notes : Copies data from right to this. If right is also a
//                 TpetraBlockMultiVector, uses Tpetra's built-in copy.
//                 Otherwise falls back to column-by-column copy.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
__attribute__((noinline)) BlockMultiVector& TpetraBlockMultiVector::operator=(const BlockMultiVector& right)
{
  if (this != &right)
  {
    const TpetraBlockMultiVector* t_right = dynamic_cast<const TpetraBlockMultiVector*>( &right );
    if (t_right)
    {
      // Same type — direct Tpetra assignment
      if (aMultiVector_ && t_right->aMultiVector_)
      {
        *aMultiVector_ = *(t_right->aMultiVector_);
      }
    }
    else
    {
      // Try assigning from a regular MultiVector
      const TpetraVectorAccess* t_right_mv = dynamic_cast<const TpetraVectorAccess*>( &right );
      if (t_right_mv && aMultiVector_)
      {
        *aMultiVector_ = t_right_mv->tpetraObj();
      }
    }
  }
  return *this;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::operator= (MultiVector)
// Purpose       : Assignment from a MultiVector
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
__attribute__((noinline)) BlockMultiVector& TpetraBlockMultiVector::operator=(const MultiVector& right)
{
  if (this != &right)
  {
    const TpetraVectorAccess* t_right = dynamic_cast<const TpetraVectorAccess*>( &right );
    if (t_right && aMultiVector_)
    {
      *aMultiVector_ = t_right->tpetraObj();
    }
  }
  return *this;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::operator()
// Purpose       : Direct access to element by local indices
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
double * TpetraBlockMultiVector::operator() (int row_lid, int col_lid)
{
  if (aMultiVector_->getLocalLength() && (row_lid >= 0 && col_lid >= 0))
    return &(aMultiVector_->getDataNonConst(col_lid)[row_lid]);
  else
    return &groundNode_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::operator() const
// Purpose       : Direct const access to element by local indices
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
const double * TpetraBlockMultiVector::operator() (int row_lid, int col_lid) const
{
  if (aMultiVector_->getLocalLength() && (row_lid >= 0 && col_lid >= 0))
    return &(aMultiVector_->getData(col_lid)[row_lid]);
  else
    return &groundNode_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::clone
// Purpose       : Clone shape, not values
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
MultiVector* TpetraBlockMultiVector::clone() const
{
  MultiVector* new_vec = new TpetraBlockMultiVector(
    numBlocks_, numVectors(), Teuchos::rcp(parallelMap_, false), subBlockMap_ );
  return new_vec;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::cloneCopy
// Purpose       : Clone shape and values
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
MultiVector* TpetraBlockMultiVector::cloneCopy() const
{
  TpetraBlockMultiVector* new_vec = new TpetraBlockMultiVector(
    numBlocks_, numVectors(), Teuchos::rcp(parallelMap_, false), subBlockMap_ );
  new_vec->TpetraBlockMultiVector::operator=(*this);
  return new_vec;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::dotProduct
// Purpose       : Dot product of each column
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
void TpetraBlockMultiVector::dotProduct(const MultiVector & y, std::vector<double>& d) const
{
  const TpetraVectorAccess* t_y = dynamic_cast<const TpetraVectorAccess *>( &y );

  int xnum = numVectors();
  int ynum = y.numVectors();

  if (xnum == ynum)
  {
    // Let Tpetra handle this.
    Teuchos::ArrayView<double> dView(d.data(), d.size());
    aMultiVector_->dot(t_y->tpetraObj(), dView);
  }
  else if (xnum == 1 || ynum == 1)
  {
    int maxDim = ( xnum > ynum ) ? xnum : ynum;
    if (maxDim == xnum)
    {
      // Dot each column of this with the single column of y
      auto yVec = t_y->tpetraObj().getVector(0);
      for (int i = 0; i < maxDim; ++i)
      {
        auto xVec = aMultiVector_->getVector(i);
        d[i] = xVec->dot(*yVec);
      }
    }
    else
    {
      // Dot each column of y with the single column of this
      auto xVec = aMultiVector_->getVector(0);
      for (int i = 0; i < maxDim; ++i)
      {
        auto yVec = t_y->tpetraObj().getVector(i);
        d[i] = xVec->dot(*yVec);
      }
    }
  }
  else
  {
    Xyce::Report::DevelFatal().in("dotProduct")
      << "Cannot perform dot product with vectors of dimension " << xnum << " and " << ynum;
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::scale
// Purpose       : Scale all entries by a constant
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
void TpetraBlockMultiVector::scale(const double a)
{
  if (globalLength())
  {
    aMultiVector_->scale(a);
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::multiply
// Purpose       : Element-wise multiplication: this = this @ x
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
void TpetraBlockMultiVector::multiply(const MultiVector & x)
{
  const TpetraVectorAccess* t_x = dynamic_cast<const TpetraVectorAccess *>( &x );
  if (t_x)
  {
    int numVecs = numVectors();
    for (int j = 0; j < numVecs; ++j)
    {
      auto thisVec = aMultiVector_->getVectorNonConst(j);
      auto xVec = t_x->tpetraObj().getVector(j);
      thisVec->elementWiseMultiply(1.0, *thisVec, *xVec, 0.0);
    }
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::update (one vector)
// Purpose       : this = s*this + a*A
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
void TpetraBlockMultiVector::update( double a, const MultiVector & A, double s )
{
  if (globalLength())
  {
    const TpetraVectorAccess* t_A = dynamic_cast<const TpetraVectorAccess *>( &A );
    aMultiVector_->update( a, t_A->tpetraObj(), s );
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::update (two vectors)
// Purpose       : this = s*this + a*A + b*B
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
void TpetraBlockMultiVector::update( double a, const MultiVector & A,
                                     double b, const MultiVector & B,
                                     double s )
{
  if (globalLength())
  {
    const TpetraVectorAccess* t_A = dynamic_cast<const TpetraVectorAccess *>( &A );
    const TpetraVectorAccess* t_B = dynamic_cast<const TpetraVectorAccess *>( &B );
    aMultiVector_->update( a, t_A->tpetraObj(), b, t_B->tpetraObj(), s );
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::lpNorm
// Purpose       : Compute l_p norm
// Special Notes : Only p=1 and p=2 supported.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
int TpetraBlockMultiVector::lpNorm(const int p, double * result) const
{
  int TpetraError = -1;
  static const char *methodMsg = "TpetraBlockMultiVector::lpNorm - ";

  Teuchos::ArrayView<double> resultView(result, 1);
  if (p == 1)
    aMultiVector_->norm1(resultView);
  else if (p == 2)
    aMultiVector_->norm2(resultView);
  else
    Xyce::Report::DevelFatal0().in(methodMsg) << "Requested norm is not supported";

  return TpetraError;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::infNorm
// Purpose       : Infinity norm (with optional index)
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
int TpetraBlockMultiVector::infNorm(double * result, int * index) const
{
  static const char *methodMsg = "TpetraBlockMultiVector::infNorm - ";

  int TpetraError = 0;

  if (!index)
  {
    Teuchos::ArrayView<double> resultView(result, 1);
    aMultiVector_->normInf(resultView);
  }
  else
  {
    int numProcs = pdsComm_->numProc();
    int numVectors = aMultiVector_->getNumVectors();
    int myLength = aMultiVector_->getLocalLength();

    // Compute local max values and indices
    std::vector<int> indexTemp(numVectors, 0);
    std::vector<double> doubleTemp(numVectors, 0.0);

    for (int i = 0; i < numVectors; i++)
    {
      indexTemp[i] = -1;
      doubleTemp[i] = 0.0;
      auto data = aMultiVector_->getData(i);
      for (int j = 0; j < myLength; j++)
      {
        double tmp = std::abs(data[j]);
        if (tmp > doubleTemp[i])
        {
          doubleTemp[i] = tmp;
          indexTemp[i] = j;
        }
      }
      // Convert indexTemp from local to global ID
      if (indexTemp[i] > -1)
        indexTemp[i] = static_cast<int>(aMultiVector_->getMap()->getGlobalElement(indexTemp[i]));
    }

    if (numProcs > 1)
    {
      // Gather all local maximum values and indices
      std::vector<int> indexTempAll(numVectors * numProcs, 0);
      std::vector<double> doubleTempAll(numVectors * numProcs, 0.0);

      Parallel::AllGather(pdsComm_->comm(), indexTemp, indexTempAll);
      Parallel::AllGather(pdsComm_->comm(), doubleTemp, doubleTempAll);

      // Compute the global infNorm and index
      for (int i = 0; i < numVectors; i++)
      {
        result[i] = doubleTempAll[i];
        index[i] = indexTempAll[i];
        for (int j = 1; j < numProcs; j++)
        {
          if (doubleTempAll[j * numVectors + i] > result[i])
          {
            result[i] = doubleTempAll[j * numVectors + i];
            index[i] = indexTempAll[j * numVectors + i];
          }
        }
      }
    }
    else
    {
      for (int i = 0; i < numVectors; i++)
      {
        result[i] = doubleTemp[i];
        index[i] = indexTemp[i];
      }
    }
  }

  return TpetraError;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::wRMSNorm
// Purpose       : Weighted root-mean-square norm
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
int TpetraBlockMultiVector::wRMSNorm(const MultiVector & weights, double * result) const
{
  const TpetraVectorAccess* t_weights = dynamic_cast<const TpetraVectorAccess *>( &weights );
  int TpetraError = 0;
  if (t_weights)
  {
    // Tpetra doesn't have normWeighted, so implement manually:
    // result = sqrt( sum( (this_i * w_i)^2 ) ) for each vector
    int numVecs = numVectors();
    int len = localLength();
    for (int j = 0; j < numVecs; ++j)
    {
      auto thisData = aMultiVector_->getData(j);
      auto wData = t_weights->tpetraObj().getData(j);
      double sum = 0.0;
      for (int i = 0; i < len; ++i)
      {
        double val = thisData[i] * wData[i];
        sum += val * val;
      }
      result[j] = std::sqrt(sum);
    }
  }

  if (DEBUG_LINEAR)
    processError( "TpetraBlockMultiVector::wRMSNorm - ", TpetraError);

  return TpetraError;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::wMaxNorm
// Purpose       : Weighted max-norm
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
int TpetraBlockMultiVector::wMaxNorm(const MultiVector & weights, double * result, int * index) const
{
  int length  = localLength();
  int numVecs = numVectors();
  int numProcs = pdsComm_->numProc();
  double tmpVal = 0.0;

  std::vector<int> indexTemp( numVecs, 0 ), indexTempAll( numVecs*numProcs, 0 );
  std::vector<double> doubleTemp( numVecs, 0.0 ), doubleTempAll( numVecs*numProcs, 0.0 );

  for (int i = 0;  i < numVecs; ++i)
  {
    indexTemp[i] = -1;
    doubleTemp[i] = 0.0;
    if (length)
    {
      doubleTemp[i] = fabs(*(*this)(0,i)) / (*weights(0,i));
      indexTemp[i] = 0;
      for (int j = 1; j < length; ++j)
      {
        tmpVal = fabs(*(*this)(j,i)) / (*weights(j,i));
        if (tmpVal > doubleTemp[i])
        {
          doubleTemp[i] = tmpVal;
          indexTemp[i] = j;
        }
      }
    }
  }

  if (numProcs > 1)
  {
    Parallel::AllGather( pdsComm_->comm(), indexTemp, indexTempAll );
    Parallel::AllGather( pdsComm_->comm(), doubleTemp, doubleTempAll );

    for (int i=0; i < numVecs; i++)
    {
      result[i] = doubleTempAll[i];
      if (index)
        index[i] = indexTempAll[i];
      for (int j=1; j < numProcs; j++)
      {
        if ( doubleTempAll[j*numVecs + i] > result[i] )
        {
          result[i] = doubleTempAll[j*numVecs + i];
          if (index)
            index[i] = indexTempAll[j*numVecs + i];
        }
      }
    }
  }
  else
  {
    for (int i=0; i < numVecs; i++)
    {
      result[i] = doubleTemp[i];
      if (index)
        index[i] = indexTemp[i];
    }
  }

  return 0;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::putScalar
// Purpose       : Fill with constant value
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
void TpetraBlockMultiVector::putScalar(const double scalar)
{
  if (globalLength())
  {
    aMultiVector_->putScalar(scalar);
    groundNode_ = scalar;
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::addScalar
// Purpose       : Add constant to all entries
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
void TpetraBlockMultiVector::addScalar(const double scalar)
{
  int length  = aMultiVector_->getLocalLength();
  int numVecs = numVectors();

  for (int i = 0; i < numVecs; ++i)
  {
    auto data = aMultiVector_->getDataNonConst(i);
    for (int j = 0; j < length; ++j)
      data[j] += scalar;
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::absValue
// Purpose       : Absolute value element-wise
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
void TpetraBlockMultiVector::absValue(const MultiVector & A)
{
  const TpetraVectorAccess* t_A = dynamic_cast<const TpetraVectorAccess *>( &A );
  aMultiVector_->abs(t_A->tpetraObj());
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::reciprocal
// Purpose       : Reciprocal element-wise
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
void TpetraBlockMultiVector::reciprocal(const MultiVector & A)
{
  const TpetraVectorAccess* t_A = dynamic_cast<const TpetraVectorAccess *>( &A );
  aMultiVector_->reciprocal(t_A->tpetraObj());
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::getVectorView
// Purpose       : Const view of individual vector
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
const Vector* TpetraBlockMultiVector::getVectorView(int index) const
{
  // Use the block from blocks_ vector, which is already a wrapped TpetraMultiVecImpl.
  // We need to extract a single Tpetra::Vector from it.
  Teuchos::RCP<const Tpetra::Vector<Scalar,LO,GO,Node>> tvec = aMultiVector_->getVector(index);
  const Vector* vec = new TpetraVector(
    const_cast<Tpetra::Vector<Scalar,LO,GO,Node>*>(tvec.get()), false );
  return vec;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::getNonConstVectorView
// Purpose       : Non-const view of individual vector
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
Vector* TpetraBlockMultiVector::getNonConstVectorView(int index)
{
  Teuchos::RCP<Tpetra::Vector<Scalar,LO,GO,Node>> tvec = aMultiVector_->getVectorNonConst(index);
  Vector* vec = new TpetraVector( tvec.get(), false );
  return vec;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::getVectorViewAssembled
// Purpose       : Const view of assembled vector
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
const Vector* TpetraBlockMultiVector::getVectorViewAssembled(int index) const
{
  return getVectorView(index);
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::getNonConstVectorViewAssembled
// Purpose       : Non-const view of assembled vector
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
Vector* TpetraBlockMultiVector::getNonConstVectorViewAssembled(int index)
{
  return getNonConstVectorView(index);
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::vectorImport
// Purpose       : Import using TpetraImport object
// Special Notes : Not yet implemented for block multi-vector.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
bool TpetraBlockMultiVector::vectorImport(const MultiVector * vec, Importer * importer)
{
  return true;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::getElementByGlobalIndex
// Purpose       : Get element by global index
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
const double & TpetraBlockMultiVector::getElementByGlobalIndex(
  const long long & global_index, const int & vec_index) const
{
  if (parallelMap_)
  {
    int i = parallelMap_->globalToLocalIndex(global_index);
    if (i != -1)
    {
      auto data = aMultiVector_->getData(vec_index);
      return data[i];
    }
    else
    {
      std::stringstream message("getElementByGlobalIndex: failed to find MultiVector global index. global_index = ");
      message << global_index;
      Report::DevelFatal() << message.str();
    }
  }

  // Fallback — should not reach here in normal usage
  return groundNode_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::setElementByGlobalIndex
// Purpose       : Set element by global index
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
bool TpetraBlockMultiVector::setElementByGlobalIndex(const long long & global_index,
                                                      const double & val,
                                                      const int & vec_index)
{
  if (parallelMap_)
  {
    if (global_index != -1)
    {
      int i = parallelMap_->globalToLocalIndex(global_index);
      if (i != -1)
      {
        auto data = aMultiVector_->getDataNonConst(vec_index);
        data[i] = val;
        return true;
      }
      else
      {
        Xyce::Report::DevelFatal().in("setElementByGlobalIndex")
          << "Failed to find MultiVector global index: " << global_index;
        return false;
      }
    }
  }

  return true;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::sumElementByGlobalIndex
// Purpose       : Add to element by global index
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
bool TpetraBlockMultiVector::sumElementByGlobalIndex(const long long & global_index,
                                                      const double & val,
                                                      const int & vec_index)
{
  if (parallelMap_)
  {
    if (global_index != -1)
    {
      int i = parallelMap_->globalToLocalIndex(global_index);
      if (i != -1)
      {
        auto data = aMultiVector_->getDataNonConst(vec_index);
        data[i] += val;
        return true;
      }
      else
      {
        Report::DevelFatal()
          << "sumElementByGlobalIndex: failed to find MultiVector global index ";
        return false;
      }
    }
  }

  return true;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::processError
// Purpose       : Process Tpetra error codes
// Special Notes :
// Scope         : Private
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
void TpetraBlockMultiVector::processError(const char *methodMsg, int error) const
{
  switch (error)
  {
  case 0:
    break;
  default:
    Xyce::Report::DevelFatal0().in(methodMsg) << "Function returned with an error.";
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::print
// Purpose       : Print multi-vector to ostream
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
void TpetraBlockMultiVector::print(std::ostream &os) const
{
  aMultiVector_->print(os);

  if (VERBOSE_LINEAR)
  {
    os << "TpetraBlockMultiVector: " << numBlocks_ << " blocks, "
       << numVectors() << " vectors" << std::endl;
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockMultiVector::writeToFile
// Purpose       : Write multi-vector to file
// Special Notes : Simple text format for debugging.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 06/22/11
//-----------------------------------------------------------------------------
void TpetraBlockMultiVector::writeToFile( const char * filename, bool useLIDs, bool mmFormat ) const
{
  if (!mmFormat)
  {
    Teuchos::RCP<const Teuchos::Comm<int>> comm = aMultiVector_->getMap()->getComm();
    int numProcs = comm->getSize();
    int thisProc = comm->getRank();
    int masterRank = 0;

    int numVecs = numVectors();

    for (int p = 0; p < numProcs; ++p)
    {
      comm->barrier();

      if (p == thisProc)
      {
        FILE *file = NULL;

        if (masterRank == thisProc)
        {
          file = fopen(filename, "w");
          fprintf(file, "numVectors: %d\n", numVecs);
          fprintf(file, "numGlobalElements: %d\n", aMultiVector_->getGlobalLength());
        }
        else
          file = fopen(filename, "a");

        int numLocal = aMultiVector_->getLocalLength();
        for (int j = 0; j < numVecs; ++j)
        {
          auto data = aMultiVector_->getData(j);
          for (int i = 0; i < numLocal; ++i)
          {
            if (useLIDs)
              fprintf(file, "%d %d %26.18e\n", i, j, data[i]);
            else
            {
              GO globalIdx = aMultiVector_->getMap()->getGlobalElement(i);
              fprintf(file, "%d %d %26.18e\n", globalIdx, j, data[i]);
            }
          }
        }

        fclose(file);
      }
    }
  }
  else
  {
    // MatrixMarket format
    Tpetra::MatrixMarket::Writer<TpetraCrsMatrix>::writeDenseFile(
      std::string(filename), *aMultiVector_);
  }
}

} // namespace Linear
} // namespace Xyce
