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
// Purpose        : Implementation file for Tpetra-based block vector type.
//                  Wraps a Tpetra::MultiVector with numBlocks columns,
//                  where each column represents a block.
//
// Special Notes  : Migrated from Epetra::BlockVector to Tpetra::MultiVector
//                 for Trilinos 17.x compatibility.
//
// Creator       : Scott A. Hutchinson, SNL, Parallel Computational Sciences
// Creation Date : 05/20/00
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>
#include <N_LAS_TpetraBlockVector.h>
#include <N_LAS_TpetraVector.h>
#include <N_LAS_BlockSystemHelpers.h>
#include <N_PDS_ParMap.h>
#include <N_PDS_Comm.h>
#include <N_PDS_Serial.h>
#include <N_PDS_MPI.h>
#include <N_PDS_ParHelpers.h>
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
// Function      : TpetraBlockVector::TpetraBlockVector
// Purpose       : Constructor with explicit number of blocks and sub-block map
// Special Notes : Creates a Tpetra::MultiVector with numBlocks columns.
//                 Each column is a block; sub-block views are stored in blocks_.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/20/00
//-----------------------------------------------------------------------------
TpetraBlockVector::TpetraBlockVector( int numBlocks,
                          const Teuchos::RCP<const Parallel::ParMap> & globalMap,
                          const Teuchos::RCP<const Parallel::ParMap> & subBlockMap,
                          int augmentRows )
  : parallelMap_(globalMap.get()),
    vecOwned_(true),
    mapOwned_(false),
    groundNode_(0.0),
    blocksViewGlobalVec_(false),
    globalBlockSize_(0),
    localBlockSize_(0),
    overlapBlockSize_(0),
    numBlocks_(numBlocks),
    augmentCount_(augmentRows),
    startBlock_(0),
    endBlock_(numBlocks - 1),
    newBlockMap_(subBlockMap)
{
  pdsComm_ = Teuchos::rcp( &globalMap->pdsComm(), false );

  globalBlockSize_ = globalMap->numGlobalEntities();
  localBlockSize_ = globalMap->numLocalEntities();

  const Parallel::TpetraParMap& t_map = dynamic_cast<const Parallel::TpetraParMap&>( *globalMap );
  aMultiVector_ = new TpetraMultiVector( t_map.tpetraMap(), static_cast<size_t>(numBlocks) );

  // Create sub-vector views for each block
  for (int i = 0; i < numBlocks; ++i)
  {
    Teuchos::RCP<Tpetra::Vector<Scalar,LO,GO,Node>> tpetraVec = aMultiVector_->getVectorNonConst(i);
    blocks_.push_back( Teuchos::rcp( new TpetraVector( tpetraVec.get(), false ) ) );
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::TpetraBlockVector
// Purpose       : Constructor with block size (auto-computes numBlocks)
// Special Notes : Computes numBlocks from globalLength / blockSize.
//                 Creates a Tpetra::MultiVector with numBlocks columns.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/20/00
//-----------------------------------------------------------------------------
TpetraBlockVector::TpetraBlockVector( int blockSize,
                          const Teuchos::RCP<const Parallel::ParMap> & globalMap,
                          int augmentRows )
  : parallelMap_(globalMap.get()),
    vecOwned_(true),
    mapOwned_(false),
    groundNode_(0.0),
    blocksViewGlobalVec_(false),
    globalBlockSize_(blockSize),
    localBlockSize_(0),
    overlapBlockSize_(0),
    numBlocks_(0),
    augmentCount_(augmentRows),
    startBlock_(0),
    endBlock_(0)
{
  pdsComm_ = Teuchos::rcp( &globalMap->pdsComm(), false );

  int globalLength = globalMap->numGlobalEntities();
  numBlocks_ = globalLength / blockSize;
  if (globalLength % blockSize > 0) numBlocks_++;

  localBlockSize_ = globalMap->numLocalEntities();

  const Parallel::TpetraParMap& t_map = dynamic_cast<const Parallel::TpetraParMap&>( *globalMap );
  aMultiVector_ = new TpetraMultiVector( t_map.tpetraMap(), static_cast<size_t>(numBlocks_) );

  for (int i = 0; i < numBlocks_; ++i)
  {
    Teuchos::RCP<Tpetra::Vector<Scalar,LO,GO,Node>> tpetraVec = aMultiVector_->getVectorNonConst(i);
    blocks_.push_back( Teuchos::rcp( new TpetraVector( tpetraVec.get(), false ) ) );
  }

  newBlockMap_ = Teuchos::rcp( globalMap.get(), false );
  endBlock_ = numBlocks_ - 1;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::TpetraBlockVector
// Purpose       : Constructor from existing Vector (single-block copy)
// Special Notes : Copies data from input vector into the first block.
//                 Creates a single-column MultiVector.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/20/00
//-----------------------------------------------------------------------------
TpetraBlockVector::TpetraBlockVector( const Vector * right, int blockSize )
  : parallelMap_(0),
    vecOwned_(true),
    mapOwned_(false),
    groundNode_(0.0),
    blocksViewGlobalVec_(false),
    globalBlockSize_(blockSize),
    localBlockSize_(0),
    overlapBlockSize_(0),
    numBlocks_(1),
    augmentCount_(0),
    startBlock_(0),
    endBlock_(0)
{
  // Copy data from input vector into the first block
  const TpetraVectorAccess* t_right = dynamic_cast<const TpetraVectorAccess*>( right );
  if (t_right)
  {
    // Create a single-column multi-vector
    Teuchos::RCP<const TpetraMap> map = t_right->tpetraObj().getMap();
    aMultiVector_ = new TpetraMultiVector( map, 1 );
    Teuchos::RCP<Tpetra::Vector<Scalar,LO,GO,Node>> aColVec = aMultiVector_->getVectorNonConst(0);
    Teuchos::RCP<const Tpetra::Vector<Scalar,LO,GO,Node>> rColVec = t_right->tpetraObj().getVector(0);
    *aColVec = *rColVec;

    blocks_.push_back( Teuchos::rcp( new TpetraVector(
      const_cast<TpetraMultiVector*>(static_cast<const TpetraMultiVector*>(aColVec.get())), false ) ) );

    pdsComm_ = Teuchos::rcp( Xyce::Parallel::createPDSComm() );
    parallelMap_ = NULL;  // No ParMap
  }
  else
  {
    Xyce::Report::DevelFatal0() << "TpetraBlockVector: cannot cast input vector to TpetraVectorAccess";
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::~TpetraBlockVector
// Purpose       : Destructor
// Special Notes : Manages raw pointer cleanup for aMultiVector_ and parallelMap_.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/20/00
//-----------------------------------------------------------------------------
TpetraBlockVector::~TpetraBlockVector()
{
  if (vecOwned_)
    delete aMultiVector_;
  if (mapOwned_)
    delete parallelMap_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::operator=(const BlockVector&)
// Purpose       : Assignment operator (BlockVector version)
// Special Notes : Copies data from another TpetraBlockVector.
//                 Falls back to assigning from a single Vector into block 0.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/20/00
//-----------------------------------------------------------------------------
__attribute__((noinline)) BlockVector & TpetraBlockVector::operator=(const BlockVector & right)
{
  const TpetraBlockVector* t_right = dynamic_cast<const TpetraBlockVector*>( &right );
  if (t_right)
  {
    // Copy the multi-vector data
    if (aMultiVector_ && t_right->aMultiVector_)
    {
      *aMultiVector_ = *(t_right->aMultiVector_);
    }
  }
  else
  {
    // Try assigning from a regular vector into block 0
    const TpetraVectorAccess* t_right_vec = dynamic_cast<const TpetraVectorAccess*>( &right );
    if (t_right_vec && numBlocks_ > 0)
    {
      Teuchos::RCP<Tpetra::Vector<Scalar,LO,GO,Node>> aColVec = aMultiVector_->getVectorNonConst(0);
      Teuchos::RCP<const Tpetra::Vector<Scalar,LO,GO,Node>> rColVec = t_right_vec->tpetraObj().getVector(0);
      *aColVec = *rColVec;
    }
  }
  return *this;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::operator=(const Vector&)
// Purpose       : Assignment operator (Vector version)
// Special Notes : Copies data from a single Vector into block 0.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/20/00
//-----------------------------------------------------------------------------
__attribute__((noinline)) BlockVector & TpetraBlockVector::operator=(const Vector & right)
{
  const TpetraVectorAccess* t_right = dynamic_cast<const TpetraVectorAccess*>( &right );
  if (t_right && numBlocks_ > 0)
  {
    Teuchos::RCP<Tpetra::Vector<Scalar,LO,GO,Node>> aColVec = aMultiVector_->getVectorNonConst(0);
    Teuchos::RCP<const Tpetra::Vector<Scalar,LO,GO,Node>> rColVec = t_right->tpetraObj().getVector(0);
    *aColVec = *rColVec;
  }
  return *this;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::cloneVector
// Purpose       : Clone vector shape (not values)
// Special Notes : Returns a new TpetraBlockVector with the same structure.
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 04/09/03
//-----------------------------------------------------------------------------
Vector* TpetraBlockVector::cloneVector() const
{
  return new TpetraBlockVector( numBlocks_, Teuchos::rcp(parallelMap_, false), newBlockMap_, augmentCount_ );
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::cloneCopyVector
// Purpose       : Clone vector shape and values
// Special Notes : Returns a new TpetraBlockVector with the same structure and data.
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 04/09/03
//-----------------------------------------------------------------------------
Vector* TpetraBlockVector::cloneCopyVector() const
{
  TpetraBlockVector* newVec = new TpetraBlockVector( numBlocks_, Teuchos::rcp(parallelMap_, false), newBlockMap_, augmentCount_ );
  newVec->TpetraBlockVector::operator=(*this);
  return newVec;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::dotProduct
// Purpose       : Dot product with another vector
// Special Notes : Uses Tpetra::MultiVector::dot for efficient computation.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/20/00
//-----------------------------------------------------------------------------
double TpetraBlockVector::dotProduct(const Vector & y) const
{
  double result = 0.0;
  const TpetraVectorAccess* t_y = dynamic_cast<const TpetraVectorAccess *>( &y );
  if (t_y)
  {
    Teuchos::ArrayView<double> resultView(&result, 1);
    aMultiVector_->dot(t_y->tpetraObj(), resultView);
  }
  return result;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::dotProduct (MultiVector version)
// Purpose       : Dot product of each column
// Special Notes : Computes dot product of each column of *this with each column of y.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/22/00
//-----------------------------------------------------------------------------
void TpetraBlockVector::dotProduct(const MultiVector & y, std::vector<double>& d) const
{
  const TpetraVectorAccess* t_y = dynamic_cast<const TpetraVectorAccess *>( &y );
  if (t_y)
  {
    int ynum = y.numVectors();
    d.resize(ynum);
    Teuchos::ArrayView<double> dView(d.data(), d.size());
    aMultiVector_->dot(t_y->tpetraObj(), dView);
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::scale
// Purpose       : Scale all entries by a constant
// Special Notes : Uses Tpetra::MultiVector::scale for efficient operation.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/23/00
//-----------------------------------------------------------------------------
void TpetraBlockVector::scale(const double a)
{
  aMultiVector_->scale(a);
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::putScalar
// Purpose       : Fill with constant value
// Special Notes : Uses Tpetra::MultiVector::putScalar.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/23/00
//-----------------------------------------------------------------------------
void TpetraBlockVector::putScalar(const double scalar)
{
  aMultiVector_->putScalar(scalar);
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::lpNorm
// Purpose       : Compute l_p norm
// Special Notes : Only p=1 and p=2 supported.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/23/00
//-----------------------------------------------------------------------------
int TpetraBlockVector::lpNorm(const int p, double * result) const
{
  int TpetraError = -1;
  Teuchos::ArrayView<double> resultView(result, 1);
  if (p == 1)
    aMultiVector_->norm1(resultView);
  else if (p == 2)
    aMultiVector_->norm2(resultView);
  else
    Xyce::Report::DevelFatal0() << "TpetraBlockVector::lpNorm: Requested norm is not supported";
  return TpetraError;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::infNorm
// Purpose       : Infinity norm (with optional index)
// Special Notes : In parallel, gathers local max values and indices from all procs.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 01/16/01
//-----------------------------------------------------------------------------
int TpetraBlockVector::infNorm(double * result, int * index) const
{
  int TpetraError = 0;
  if (!index)
  {
    Teuchos::ArrayView<double> resultView(result, 1);
    aMultiVector_->normInf(resultView);
  }
  else
  {
    int numVectors = aMultiVector_->getNumVectors();
    int myLength = aMultiVector_->getLocalLength();

    // Compute local max values and indices manually
    // (Tpetra::MultiVector::normInf doesn't return indices)
    std::vector<int> localIndices(numVectors, -1);
    std::vector<double> localNorms(numVectors, 0.0);
    for (int j = 0; j < numVectors; ++j)
    {
      auto data = aMultiVector_->getData(j);
      for (int i = 0; i < myLength; ++i)
      {
        double val = std::abs(data[i]);
        if (val > localNorms[j])
        {
          localNorms[j] = val;
          localIndices[j] = i;
        }
      }
      // Convert local index to global
      if (localIndices[j] >= 0)
        localIndices[j] = static_cast<int>(aMultiVector_->getMap()->getGlobalElement(localIndices[j]));
    }

    int numProcs = pdsComm_->numProc();
    if (numProcs > 1)
    {
      std::vector<int> indexTempAll(numVectors * numProcs, 0);
      std::vector<double> doubleTempAll(numVectors * numProcs, 0.0);
      Parallel::AllGather(pdsComm_->comm(), localIndices, indexTempAll);
      Parallel::AllGather(pdsComm_->comm(), localNorms, doubleTempAll);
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
  }
  return TpetraError;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::wRMSNorm
// Purpose       : Weighted root-mean-square norm
// Special Notes : Uses Tpetra::MultiVector::normWeighted.
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 10/12/00
//-----------------------------------------------------------------------------
int TpetraBlockVector::wRMSNorm(const MultiVector & weights, double * result) const
{
  const TpetraVectorAccess* t_weights = dynamic_cast<const TpetraVectorAccess *>( &weights );
  int TpetraError = 0;
  if (t_weights)
  {
    // Tpetra doesn't have normWeighted for MultiVector, implement manually:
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
  return TpetraError;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::wMaxNorm
// Purpose       : Weighted max-norm
// Special Notes : Computes max |v_i| / |w_i| across all blocks.
//                 In parallel, gathers results from all procs.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 03/19/01
//-----------------------------------------------------------------------------
int TpetraBlockVector::wMaxNorm(const MultiVector & weights, double * result, int * index) const
{
  int length = localLength();
  int numVecs = numVectors();
  int numProcs = pdsComm_->numProc();
  double tmpVal = 0.0;

  std::vector<int> indexTemp(numVecs, 0), indexTempAll(numVecs*numProcs, 0);
  std::vector<double> doubleTemp(numVecs, 0.0), doubleTempAll(numVecs*numProcs, 0.0);

  for (int i = 0; i < numVecs; ++i)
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
    Parallel::AllGather(pdsComm_->comm(), indexTemp, indexTempAll);
    Parallel::AllGather(pdsComm_->comm(), doubleTemp, doubleTempAll);
    for (int i = 0; i < numVecs; i++)
    {
      result[i] = doubleTempAll[i];
      if (index) index[i] = indexTempAll[i];
      for (int j = 1; j < numProcs; j++)
      {
        if (doubleTempAll[j*numVecs + i] > result[i])
        {
          result[i] = doubleTempAll[j*numVecs + i];
          if (index) index[i] = indexTempAll[j*numVecs + i];
        }
      }
    }
  }
  else
  {
    for (int i = 0; i < numVecs; i++)
    {
      result[i] = doubleTemp[i];
      if (index) index[i] = indexTemp[i];
    }
  }

  return 0;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::update (one vector)
// Purpose       : this = s*this + a*A
// Special Notes : Uses Tpetra::MultiVector::update.
// Scope         : Public
// Creator       : Rob Hoekstra, SNL
// Creation Date : 02/04/02
//-----------------------------------------------------------------------------
void TpetraBlockVector::update(double a, const MultiVector & A, double s)
{
  const TpetraVectorAccess* t_A = dynamic_cast<const TpetraVectorAccess *>( &A );
  if (t_A)
    aMultiVector_->update( a, t_A->tpetraObj(), s );
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::update (two vectors)
// Purpose       : this = s*this + a*A + b*B
// Special Notes : Uses Tpetra::MultiVector::update.
// Scope         : Public
// Creator       : Rob Hoekstra, SNL
// Creation Date : 02/04/02
//-----------------------------------------------------------------------------
void TpetraBlockVector::update(double a, const MultiVector & A, double b, const MultiVector & B, double s)
{
  const TpetraVectorAccess* t_A = dynamic_cast<const TpetraVectorAccess *>( &A );
  const TpetraVectorAccess* t_B = dynamic_cast<const TpetraVectorAccess *>( &B );
  if (t_A && t_B)
    aMultiVector_->update( a, t_A->tpetraObj(), b, t_B->tpetraObj(), s );
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::multiply
// Purpose       : Element-wise multiplication: this = this @ x
// Special Notes : Uses Tpetra::MultiVector::elementWiseMultiply.
// Scope         : Public
// Creator       : Roger P. Pawlowski, SNL
// Creation Date : 3/24/03
//-----------------------------------------------------------------------------
void TpetraBlockVector::multiply(const MultiVector & x)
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
// Function      : TpetraBlockVector::absValue
// Purpose       : Absolute value element-wise
// Special Notes : Uses Tpetra::MultiVector::abs.
// Scope         : Public
// Creator       : Robert J. Hoekstra, SNL
// Creation Date : 01/18/01
//-----------------------------------------------------------------------------
void TpetraBlockVector::absValue(const MultiVector & A)
{
  const TpetraVectorAccess* t_A = dynamic_cast<const TpetraVectorAccess *>( &A );
  if (t_A)
    aMultiVector_->abs(t_A->tpetraObj());
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::reciprocal
// Purpose       : Reciprocal element-wise
// Special Notes : Uses Tpetra::MultiVector::reciprocal.
// Scope         : Public
// Creator       : Robert J. Hoekstra, SNL
// Creation Date : 02/07/01
//-----------------------------------------------------------------------------
void TpetraBlockVector::reciprocal(const MultiVector & A)
{
  const TpetraVectorAccess* t_A = dynamic_cast<const TpetraVectorAccess *>( &A );
  if (t_A)
    aMultiVector_->reciprocal(t_A->tpetraObj());
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::getVectorView
// Purpose       : Const view of individual block (column)
// Special Notes : Returns a pointer to the sub-vector at the given block index.
// Scope         : Public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/11/08
//-----------------------------------------------------------------------------
const Vector* TpetraBlockVector::getVectorView(int index) const
{
  return blocks_[index].get();
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::getNonConstVectorView
// Purpose       : Non-const view of individual block (column)
// Special Notes : Returns a pointer to the sub-vector at the given block index.
// Scope         : Public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/11/08
//-----------------------------------------------------------------------------
Vector* TpetraBlockVector::getNonConstVectorView(int index)
{
  return blocks_[index].get();
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::getElementByGlobalIndex
// Purpose       : Get element by global index
// Special Notes : Maps global index to local, then accesses the underlying
//                 Tpetra::MultiVector data.
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 6/6/00
//-----------------------------------------------------------------------------
const double & TpetraBlockVector::getElementByGlobalIndex(const long long & global_index, const int & vec_index) const
{
  if (parallelMap_)
  {
    int i = parallelMap_->globalToLocalIndex(global_index);
    if (i != -1)
    {
      auto data = aMultiVector_->getData(vec_index);
      return data[i];
    }
  }
  // Fallback to static dummy
  static double dummy = 0.0;
  return dummy;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::setElementByGlobalIndex
// Purpose       : Set element by global index
// Special Notes : Maps global index to local, then sets the underlying data.
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 6/6/00
//-----------------------------------------------------------------------------
bool TpetraBlockVector::setElementByGlobalIndex(const long long & global_index, const double & val, const int & vec_index)
{
  if (parallelMap_)
  {
    int i = parallelMap_->globalToLocalIndex(global_index);
    if (i != -1)
    {
      auto data = aMultiVector_->getDataNonConst(vec_index);
      data[i] = val;
      return true;
    }
  }
  return false;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::sumElementByGlobalIndex
// Purpose       : Add to element by global index
// Special Notes : Maps global index to local, then adds to the underlying data.
// Scope         : Public
// Creator       : Eric Keiter, SNL
// Creation Date : 6/7/00
//-----------------------------------------------------------------------------
bool TpetraBlockVector::sumElementByGlobalIndex(const long long & global_index, const double & val, const int & vec_index)
{
  if (parallelMap_)
  {
    int i = parallelMap_->globalToLocalIndex(global_index);
    if (i != -1)
    {
      auto data = aMultiVector_->getDataNonConst(vec_index);
      data[i] += val;
      return true;
    }
  }
  return false;
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::print
// Purpose       : Print block vector to ostream
// Special Notes : Delegates to Tpetra::MultiVector::print.
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 07/14/00
//-----------------------------------------------------------------------------
void TpetraBlockVector::print(std::ostream &os) const
{
  aMultiVector_->print(os);
}

//-----------------------------------------------------------------------------
// Function      : TpetraBlockVector::writeToFile
// Purpose       : Write block vector to file
// Special Notes : Supports plain text and MatrixMarket formats.
//                 In text format, writes one file per process with barriers.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 06/19/00
//-----------------------------------------------------------------------------
void TpetraBlockVector::writeToFile(const char * filename, bool useLIDs, bool mmFormat) const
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
              fprintf(file, "%d %26.18e\n", i, data[i]);
            else
            {
              GO globalIdx = aMultiVector_->getMap()->getGlobalElement(i);
              fprintf(file, "%d %26.18e\n", globalIdx, data[i]);
            }
          }
        }
        fclose(file);
      }
    }
  }
  else
  {
    Tpetra::MatrixMarket::Writer<TpetraCrsMatrix>::writeDenseFile(
      std::string(filename), *aMultiVector_);
  }
}

} // namespace Linear
} // namespace Xyce
