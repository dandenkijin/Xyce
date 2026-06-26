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
// Purpose        : Implementation file for Tpetra-based multi-vector type.
//
// Special Notes  : Migrated from Epetra_MultiVector to Tpetra::MultiVector
//                 for Trilinos 17.x compatibility.
//
// Creator       : Scott A. Hutchinson, SNL, Parallel Computational Sciences
// Creation Date : 05/20/00
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>
#include <sstream>
#include <cstdio>

#include <N_UTL_fwd.h>
#include <N_ERH_ErrorMgr.h>
#include <N_LAS_TpetraMultiVector.h>
#include <N_LAS_TpetraVector.h>
#include <N_LAS_TpetraImporter.h>
#include <N_PDS_Comm.h>
#include <N_PDS_MPI.h>
#include <N_PDS_Serial.h>
#include <N_PDS_TpetraParMap.h>
#include <N_PDS_ParHelpers.h>
#include <N_UTL_FeatureTest.h>

#include <Tpetra_MultiVector.hpp>
#include <Tpetra_Vector.hpp>
#include <Tpetra_Import.hpp>
#include <Tpetra_Export.hpp>
#include <MatrixMarket_Tpetra.hpp>

namespace Xyce {
namespace Linear {

using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraMultiVector = Tpetra::MultiVector<Scalar, LO, GO, Node>;
using TpetraMap = Tpetra::Map<LO, GO, Node>;
using TpetraCrsMatrix = Tpetra::CrsMatrix<Scalar, LO, GO, Node>;
using TpetraImport = Tpetra::Import<LO, GO, Node>;
using TpetraExport = Tpetra::Export<LO, GO, Node>;

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::TpetraMultiVecImpl
// Purpose       : Constructor with ParMap (serial or non-overlap case)
// Special Notes :
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/20/00
//-----------------------------------------------------------------------------
TpetraMultiVecImpl::TpetraMultiVecImpl(const Parallel::ParMap & map, int numVectors)
:  parallelMap_(&map),
   overlapMap_(&map),
   importer_(0),
   exporter_(0),
   vecOwned_(true),
   mapOwned_(false),
   groundNode_(0.0)
{
  pdsComm_ = Teuchos::rcp( &map.pdsComm(), false );

  if (map.numGlobalEntities() < 0)
  {
    Report::DevelFatal().in("TpetraMultiVecImpl::TpetraMultiVecImpl")
      << "vector length too short. Vectors must be > 0 in length.";
  }
  else if (numVectors < 1)
  {
     Report::DevelFatal().in("TpetraMultiVecImpl::TpetraMultiVecImpl")
      << "numVectors < 1";
  }

  // Create a new Tpetra MultiVector and set the pointer.
  const Parallel::TpetraParMap& t_map = dynamic_cast<const Parallel::TpetraParMap&>( map );
  aMultiVector_ = new TpetraMultiVector( t_map.tpetraMap(), static_cast<size_t>(numVectors) );

  oMultiVector_ = aMultiVector_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::TpetraMultiVecImpl
// Purpose       : Constructor with assembled and overlap maps
// Special Notes : Creates overlap vector, then imports to assembled vector.
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 06/06/02
//-----------------------------------------------------------------------------
TpetraMultiVecImpl::TpetraMultiVecImpl(
  const Parallel::ParMap &        map,
  const Parallel::ParMap &        ol_map,
  int                   numVectors )
  : parallelMap_(&map),
    overlapMap_(&ol_map),
    importer_(0),
    exporter_(0),
    vecOwned_(true),
    mapOwned_(false),
    groundNode_(0.0)
{
  pdsComm_ = Teuchos::rcp( &map.pdsComm(), false );

  if (map.numGlobalEntities() < 0)
    Report::DevelFatal().in("TpetraMultiVecImpl::TpetraMultiVecImpl")
      << "vector length too short. Vectors must be > 0 in length.";

  // Create overlap MultiVector
  const Parallel::TpetraParMap& t_ol_map = dynamic_cast<const Parallel::TpetraParMap&>( ol_map );
  oMultiVector_ = new TpetraMultiVector( t_ol_map.tpetraMap(), static_cast<size_t>(numVectors) );

  // Create assembled MultiVector by importing from overlap
  const Parallel::TpetraParMap& t_map = dynamic_cast<const Parallel::TpetraParMap&>( map );
  aMultiVector_ = new TpetraMultiVector( t_map.tpetraMap(), static_cast<size_t>(numVectors) );

  if (map.pdsComm().numProc() > 1)
  {
    exporter_ = new TpetraExport( t_ol_map.tpetraMap(), t_map.tpetraMap() );
  }

  importer_ = new TpetraImport( t_ol_map.tpetraMap(), t_map.tpetraMap() );

  // Initialize assembled vector from overlap
  aMultiVector_->doImport(*oMultiVector_, *importer_, Tpetra::INSERT);
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::TpetraMultiVecImpl
// Purpose       : Copy Constructor
// Special Notes : Deep copy of the overlap vector.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/20/00
//-----------------------------------------------------------------------------
TpetraMultiVecImpl::TpetraMultiVecImpl( const TpetraMultiVecImpl & right )
: parallelMap_( right.pmap() ),
  overlapMap_( right.pmap() ),
  oMultiVector_( new TpetraMultiVector( *right.oMultiVector_ ) ),
  importer_(0),
  exporter_(0),
  pdsComm_( Teuchos::rcp( right.pdsComm(), false ) ),
  vecOwned_(true),
  mapOwned_(false),
  groundNode_(0.0)
{
  if (right.aMultiVector_ == right.oMultiVector_)
    aMultiVector_ = oMultiVector_;
  else
  {
    const Parallel::TpetraParMap* t_map = dynamic_cast<const Parallel::TpetraParMap*>( parallelMap_ );
    const Parallel::TpetraParMap* t_ol_map = dynamic_cast<const Parallel::TpetraParMap*>( overlapMap_ );

    aMultiVector_ = new TpetraMultiVector( t_map->tpetraMap(), static_cast<size_t>(right.numVectors()) );
    importer_ = new TpetraImport( t_ol_map->tpetraMap(), t_map->tpetraMap() );
    aMultiVector_->doImport(*oMultiVector_, *importer_, Tpetra::INSERT);
  }

  // Generate new exporter
  if( right.exporter_ )
  {
    const Parallel::TpetraParMap* t_map = dynamic_cast<const Parallel::TpetraParMap*>( parallelMap_ );
    const Parallel::TpetraParMap* t_ol_map = dynamic_cast<const Parallel::TpetraParMap*>( overlapMap_ );

    exporter_ = new TpetraExport( t_ol_map->tpetraMap(), t_map->tpetraMap() );
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::TpetraMultiVecImpl
// Purpose       : Constructor wrapping overlap TpetraMultiVecImpl with assembled map
// Special Notes : Creates assembled vector by importing from overlap.
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 04/09/03
//-----------------------------------------------------------------------------
TpetraMultiVecImpl::TpetraMultiVecImpl( TpetraMultiVector * overlapMV, const TpetraMap& parMap, bool isOwned )
: parallelMap_(0),
  overlapMap_(0),
  oMultiVector_( overlapMV ),
  importer_(0),
  exporter_(0),
  vecOwned_(isOwned),
  mapOwned_(false),
  groundNode_(0.0)
{
  pdsComm_ = Teuchos::rcp( Xyce::Parallel::createPDSComm() );

  // Make sure there is anything to communicate before creating importer/exporter
  if (overlapMV->getLocalLength() == parMap.getLocalNumElements())
  {
    aMultiVector_ = oMultiVector_;
  }
  else
  {
    aMultiVector_ = new TpetraMultiVector( Teuchos::rcpFromRef(parMap), static_cast<size_t>(overlapMV->getNumVectors()) );
    importer_ = new TpetraImport( overlapMV->getMap(), Teuchos::rcpFromRef(parMap) );
    aMultiVector_->doImport(*overlapMV, *importer_, Tpetra::INSERT);

    if( pdsComm_->numProc() > 1 )
      exporter_ = new TpetraExport( overlapMV->getMap(), Teuchos::rcpFromRef(parMap) );
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::TpetraMultiVecImpl
// Purpose       : Constructor wrapping existing TpetraMultiVecImpl (no map)
// Special Notes : Takes ownership of the MultiVector pointer.
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 04/09/03
//-----------------------------------------------------------------------------
TpetraMultiVecImpl::TpetraMultiVecImpl( TpetraMultiVector * origMV, bool isOwned )
: parallelMap_(0),
  overlapMap_(0),
  aMultiVector_( origMV ),
  oMultiVector_( origMV ),
  importer_(0),
  exporter_(0),
  vecOwned_(isOwned),
  mapOwned_(false),
  groundNode_(0.0)
{
  pdsComm_ = Teuchos::rcp( Xyce::Parallel::createPDSComm() );
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::operator=
// Purpose       : Assignment operator
// Special Notes :
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/20/00
//-----------------------------------------------------------------------------
MultiVector & TpetraMultiVecImpl::operator=( const MultiVector & right )
{
  if (this != &right && globalLength())
  {
    const TpetraVectorAccess* t_right = dynamic_cast<const TpetraVectorAccess *>( &right );
    const TpetraMultiVector & t_aMV = t_right->tpetraObj();
    const TpetraMultiVector & t_oMV = t_right->tpetraOverlapObj();
    if( (oMultiVector_->getGlobalLength() == t_oMV.getGlobalLength())
        && (oMultiVector_->getLocalLength() == t_oMV.getLocalLength()) )
    {
      *oMultiVector_ = t_oMV;
    }

    if( (globalLength() == right.globalLength()) && (localLength() == right.localLength()) )
    {
      *aMultiVector_ = t_aMV;
    }
    else
    {
      if (VERBOSE_LINEAR)
        Report::DevelFatal0() <<"TpetraMultiVecImpl being assigned with different mapping";
    }
  }

  return *this;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::~TpetraMultiVecImpl
// Purpose       : Destructor
// Special Notes :
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/20/00
//-----------------------------------------------------------------------------
TpetraMultiVecImpl::~TpetraMultiVecImpl()
{
  delete importer_;
  delete exporter_;
  if (vecOwned_)
  {
    delete oMultiVector_;
  }
  if (mapOwned_)
  {
    delete parallelMap_; parallelMap_=0;
    if (overlapMap_)
      delete overlapMap_;
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::clone
// Purpose       : Clone shape, not values
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 11/18/20
//-----------------------------------------------------------------------------
MultiVector* TpetraMultiVecImpl::clone() const
{
  MultiVector* new_vec = 0;
  if ( parallelMap_ )
  {
    if ( parallelMap_ == overlapMap_ )
      new_vec = new TpetraMultiVecImpl( *parallelMap_, this->numVectors() );
    else
      new_vec = new TpetraMultiVecImpl( *parallelMap_, *overlapMap_, this->numVectors() );
  }
  else
  {
    // We don't have a map, so perform a cloneCopy
    new_vec = new TpetraMultiVecImpl( *this );
  }
  return new_vec;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::cloneCopy
// Purpose       : Clone shape and values
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 11/18/20
//-----------------------------------------------------------------------------
MultiVector* TpetraMultiVecImpl::cloneCopy() const
{
  return new TpetraMultiVecImpl( *this );
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::dotProduct
// Purpose       : Dot product of each column
// Special Notes :
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/22/00
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::dotProduct(const MultiVector & y, std::vector<double>& d) const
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

    Teuchos::RCP<const Teuchos::Comm<int>> comm = aMultiVector_->getMap()->getComm();
    TpetraMap localMap(maxDim, 0, comm);
    TpetraMultiVector tmpVec(Teuchos::rcpFromRef(localMap), 1);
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
// Function      : TpetraMultiVecImpl::scale
// Purpose       : Scale all entries by a constant
// Special Notes :
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/23/00
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::scale(const double a)
{
  if (globalLength())
  {
    aMultiVector_->scale(a);
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::multiply
// Purpose       : Element-wise multiplication: this = this @ x
// Special Notes :
// Scope         : Public
// Creator       : Roger P. Pawlowski, SNL
// Creation Date : 3/24/03
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::multiply(const MultiVector &x)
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
// Function      : TpetraMultiVecImpl::update (one vector)
// Purpose       : this = s*this + a*A
// Special Notes :
// Scope         : Public
// Creator       : Rob Hoekstra, SNL
// Creation Date : 02/04/02
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::update( double a, const MultiVector & A, double s )
{
  if (globalLength())
  {
    const TpetraVectorAccess* t_A = dynamic_cast<const TpetraVectorAccess *>( &A );
    aMultiVector_->update( a, t_A->tpetraObj(), s );
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::update (two vectors)
// Purpose       : this = s*this + a*A + b*B
// Special Notes :
// Scope         : Public
// Creator       : Rob Hoekstra, SNL
// Creation Date : 02/04/02
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::update( double a, const MultiVector & A,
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
// Function      : TpetraMultiVecImpl::lpNorm
// Purpose       : Compute l_p norm
// Special Notes : Only p=1 and p=2 supported.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/23/00
//-----------------------------------------------------------------------------
int TpetraMultiVecImpl::lpNorm(const int p, double * result) const
{
  int TpetraError = -1;
  static const char *methodMsg = "TpetraMultiVecImpl::lpNorm - ";

  Teuchos::ArrayView<double> resultView(result, 1);
  if (p == 1)
    aMultiVector_->norm1(resultView);
  else if (p == 2)
    aMultiVector_->norm2(resultView);
  else
    Xyce::Report::DevelFatal0().in(methodMsg) << "Requested norm is not supported";

  if (DEBUG_LINEAR)
    processError(methodMsg, TpetraError);

  return TpetraError;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::infNorm
// Purpose       : Infinity norm (with optional index)
// Special Notes :
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 01/16/01
//-----------------------------------------------------------------------------
int TpetraMultiVecImpl::infNorm(double * result, int * index) const
{
  static const char *methodMsg = "TpetraMultiVecImpl::infNorm - ";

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
// Function      : TpetraMultiVecImpl::wRMSNorm
// Purpose       : Weighted root-mean-square norm
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 10/12/00
//-----------------------------------------------------------------------------
int TpetraMultiVecImpl::wRMSNorm(const MultiVector & weights, double * result) const
{
  const TpetraVectorAccess* t_weights = dynamic_cast<const TpetraVectorAccess *>( &weights );
  int TpetraError = 0;
  if (t_weights)
  {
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
    processError( "TpetraMultiVecImpl::wRMSNorm - ", TpetraError);

  return TpetraError;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::wMaxNorm
// Purpose       : Weighted max-norm
// Special Notes :
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 03/19/01
//-----------------------------------------------------------------------------
int TpetraMultiVecImpl::wMaxNorm(const MultiVector & weights, double * result, int * index) const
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
// Function      : TpetraMultiVecImpl::random
// Purpose       : Fill with random values
// Special Notes :
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/23/00
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::random()
{
  aMultiVector_->randomize();
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::putScalar
// Purpose       : Fill with constant value
// Special Notes :
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/23/00
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::putScalar(const double scalar)
{
  if (globalLength())
  {
    oMultiVector_->putScalar(scalar);
    groundNode_ = scalar;
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::addScalar
// Purpose       : Add constant to all entries
// Special Notes :
// Scope         : Public
// Creator       : Robert J. Hoekstra, SNL
// Creation Date : 01/18/01
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::addScalar(const double scalar)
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
// Function      : TpetraMultiVecImpl::absValue
// Purpose       : Absolute value element-wise
// Special Notes :
// Scope         : Public
// Creator       : Robert J. Hoekstra, SNL
// Creation Date : 01/18/01
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::absValue(const MultiVector & A)
{
  const TpetraVectorAccess* t_A = dynamic_cast<const TpetraVectorAccess *>( &A );
  oMultiVector_->abs(t_A->tpetraOverlapObj());
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::reciprocal
// Purpose       : Reciprocal element-wise
// Special Notes :
// Scope         : Public
// Creator       : Robert J. Hoekstra, SNL
// Creation Date : 02/07/01
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::reciprocal(const MultiVector & A)
{
  const TpetraVectorAccess* t_A = dynamic_cast<const TpetraVectorAccess *>( &A );
  oMultiVector_->reciprocal(t_A->tpetraOverlapObj());
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::operator()
// Purpose       : Direct access to element by local indices
// Special Notes :
// Scope         : Public
// Creator       : Robert J. Hoekstra, SNL
// Creation Date : 9/5/02
//-----------------------------------------------------------------------------
double * TpetraMultiVecImpl::operator() (int row_lid, int col_lid)
{
  if (oMultiVector_->getLocalLength() && (row_lid >= 0 && col_lid >= 0))
    return &(oMultiVector_->getDataNonConst(col_lid)[row_lid]);
  else
    return &groundNode_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::operator() const
// Purpose       : Direct const access to element by local indices
// Special Notes :
// Scope         : Public
// Creator       : Robert J. Hoekstra, SNL
// Creation Date : 9/5/02
//-----------------------------------------------------------------------------
const double * TpetraMultiVecImpl::operator() (int row_lid, int col_lid) const
{
  if (oMultiVector_->getLocalLength() && (row_lid >= 0 && col_lid >= 0))
    return &(oMultiVector_->getData(col_lid)[row_lid]);
  else
    return &groundNode_;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::getVectorView
// Purpose       : Const view of individual vector
// Special Notes :
// Scope         : Public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/11/08
//-----------------------------------------------------------------------------
const Vector* TpetraMultiVecImpl::getVectorView(int index) const
{
  // Create a new single-column MultiVector and copy the column data
  int len = aMultiVector_->getLocalLength();
  Teuchos::RCP<const Tpetra::Map<LO,GO,Node>> map = aMultiVector_->getMap();
  Teuchos::RCP<Tpetra::MultiVector<Scalar,LO,GO,Node>> subMV(new Tpetra::MultiVector<Scalar,LO,GO,Node>(map, 1));
  auto srcData = aMultiVector_->getData(index);
  auto dstData = subMV->getDataNonConst(0);
  for (int i = 0; i < len; ++i)
    dstData[i] = srcData[i];
  // Wrap in TpetraVector (which is-a Vector) using the constructor that takes ownership
  const Vector* vec = new TpetraVector( subMV.get(), *map, false );
  return vec;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::getNonConstVectorView
// Purpose       : Non-const view of individual vector
// Special Notes :
// Scope         : Public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/11/08
//-----------------------------------------------------------------------------
Vector* TpetraMultiVecImpl::getNonConstVectorView(int index)
{
  Vector* vec = new TpetraVector(
    oMultiVector_->getVectorNonConst(index).get(), *aMultiVector_->getMap(), false );
  return vec;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::getVectorViewAssembled
// Purpose       : Const view of assembled vector
// Special Notes :
// Scope         : Public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/11/08
//-----------------------------------------------------------------------------
const Vector* TpetraMultiVecImpl::getVectorViewAssembled(int index) const
{
  // Create a single-column subview using getVector
  Teuchos::RCP<const Tpetra::Vector<Scalar,LO,GO,Node>> tvec = aMultiVector_->getVector(index);
  const Vector* vec = new TpetraVector(
    const_cast<TpetraMultiVector*>(static_cast<const TpetraMultiVector*>(tvec.get())), false );
  return vec;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::getNonConstVectorViewAssembled
// Purpose       : Non-const view of assembled vector
// Special Notes :
// Scope         : Public
// Creator       : Todd Coffey, 1414
// Creation Date : 9/11/08
//-----------------------------------------------------------------------------
Vector* TpetraMultiVecImpl::getNonConstVectorViewAssembled(int index)
{
  Teuchos::RCP<Tpetra::Vector<Scalar,LO,GO,Node>> tvec = aMultiVector_->getVectorNonConst(index);
  Vector* vec = new TpetraVector( tvec.get(), false );
  return vec;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::fillComplete
// Purpose       : Export overlap data to assembled vector
// Special Notes : Uses Tpetra::Import to transfer data.
// Scope         : Public
// Creator       : Robert J Hoekstra, SNL
// Creation Date : 08/29/03
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::fillComplete()
{
  if ( exporter_ )
  {
    aMultiVector_->doImport(*oMultiVector_, *exporter_, Tpetra::ADD);
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::vectorImport
// Purpose       : Import using TpetraImport object
// Special Notes :
// Scope         : Public
// Creator       : Robert J Hoekstra, SNL
// Creation Date : 02/09/01
//-----------------------------------------------------------------------------
bool TpetraMultiVecImpl::vectorImport(const MultiVector * vec, Importer * importer)
{
  const TpetraVectorAccess* t_vec = dynamic_cast<const TpetraVectorAccess *>( vec );
  TpetraImporter * t_importer = dynamic_cast<TpetraImporter *>( importer );
  aMultiVector_->doImport(t_vec->tpetraObj(), t_importer->tpetraObj(), Tpetra::INSERT);
  return true;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::importOverlap
// Purpose       : Import assembled data to overlap
// Special Notes :
// Scope         : Public
// Creator       : Robert J Hoekstra, SNL
// Creation Date : 06/06/02
//-----------------------------------------------------------------------------
bool TpetraMultiVecImpl::importOverlap()
{
  bool flag = false;

  if( importer_ )
  {
    oMultiVector_->doImport( *aMultiVector_, *importer_, Tpetra::INSERT );
    flag = true;
  }

  return flag;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::getElementByGlobalIndex
// Purpose       : Get element by global index
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 6/6/00
//-----------------------------------------------------------------------------
const double & TpetraMultiVecImpl::getElementByGlobalIndex(
  const long long & global_index, const int & vec_index) const
{
  if( aMultiVector_ != oMultiVector_ )
  {
    auto oData = oMultiVector_->getData(vec_index);
    return oData[overlapMap_->globalToLocalIndex(global_index)];
  }
  else if( parallelMap_ == NULL )
  {
    auto aData = aMultiVector_->getData(vec_index);
    return aData[ aMultiVector_->getMap()->getLocalElement(global_index) ];
  }
  else
  {
    int i = parallelMap_->globalToLocalIndex(global_index);

    if (i != -1)
    {
      auto aData = aMultiVector_->getData(vec_index);
      return aData[i];
    }
    else {
      std::map<long long,double>::const_iterator it = externVectorMap_.find(global_index);
      if (it != externVectorMap_.end())
        return (*it).second;
      else
      {
        std::stringstream message("getElementByGlobalIndex: failed to find MultiVector global index. global_index = ");
        message << global_index;
        Report::DevelFatal() << message.str();
        return (*externVectorMap_.find(-1)).second;
      }
    }
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::setElementByGlobalIndex
// Purpose       : Set element by global index
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 6/6/00
//-----------------------------------------------------------------------------
bool TpetraMultiVecImpl::setElementByGlobalIndex(const long long & global_index,
                                                const double & val,
                                                const int & vec_index)
{
  if( aMultiVector_ != oMultiVector_ )
  {
    auto oData = oMultiVector_->getDataNonConst(vec_index);
    oData[overlapMap_->globalToLocalIndex(global_index)] = val;
  }
  else if( parallelMap_ == NULL )
  {
    auto oData = oMultiVector_->getDataNonConst(vec_index);
    oData[ oMultiVector_->getMap()->getLocalElement(global_index) ] = val;
  }
  else
  {
    if (global_index != -1)
    {
      int i = parallelMap_->globalToLocalIndex(global_index);

      if (i != -1)
      {
        auto aData = aMultiVector_->getDataNonConst(vec_index);
        aData[i] = val;
        return true;
      }
      else
      {
        Xyce::Report::DevelFatal().in("setElementByGlobalIndex") << "Failed to find MultiVector global index: " << global_index;
        return false;
      }
    }
  }

  return true;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::sumElementByGlobalIndex
// Purpose       : Add to element by global index
// Special Notes :
// Scope         : Public
// Creator       : Eric Keiter, SNL
// Creation Date : 6/7/00
//-----------------------------------------------------------------------------
bool TpetraMultiVecImpl::sumElementByGlobalIndex(const long long & global_index,
                                                const double & val,
                                                const int & vec_index)
{
  if( aMultiVector_ != oMultiVector_ )
  {
    auto oData = oMultiVector_->getDataNonConst(vec_index);
    oData[overlapMap_->globalToLocalIndex(global_index)] += val;
  }
  else if( parallelMap_ == NULL )
  {
    auto oData = oMultiVector_->getDataNonConst(vec_index);
    oData[ oMultiVector_->getMap()->getLocalElement(global_index) ] += val;
  }
  else
  {
    if (global_index != -1 )
    {
      int i = parallelMap_->globalToLocalIndex(global_index);

      if (i != -1)
      {
        auto aData = aMultiVector_->getDataNonConst(vec_index);
        aData[i] += val;
        return true;
      }
      else
      {
        Report::DevelFatal()
          << " sumElementByGlobalIndex: failed to find MultiVector global index ";
        return false;
      }
    }
  }

  return true;
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::processError
// Purpose       : Process Tpetra error codes
// Special Notes :
// Scope         : Private
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 05/22/00
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::processError(const char *methodMsg, int error) const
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
// Function      : TpetraMultiVecImpl::print
// Purpose       : Print multi-vector to ostream
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 07/14/00
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::print(std::ostream &os) const
{
  if (aMultiVector_ != oMultiVector_)
  {
    aMultiVector_->print(os);
  }
  oMultiVector_->print(os);

  if (VERBOSE_LINEAR)
  {
    std::map<long long, double>::const_iterator it_idM = externVectorMap_.begin();
    std::map<long long, double>::const_iterator end_idM = externVectorMap_.end();
    if (it_idM != end_idM) os << "<Extern Vector Map>" << std::endl;
    for (; it_idM != end_idM; ++it_idM)
    {
      os << "  " << it_idM->first << "\t" << it_idM->second << std::endl;
    }
    os << std::endl;
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraMultiVecImpl::writeToFile
// Purpose       : Write multi-vector to file
// Special Notes : Simple text format for debugging.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 06/19/00
//-----------------------------------------------------------------------------
void TpetraMultiVecImpl::writeToFile( const char * filename, bool useLIDs, bool mmFormat ) const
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
