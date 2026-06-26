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

#ifndef Xyce_N_LAS_TpetraBlockVector_h
#define Xyce_N_LAS_TpetraBlockVector_h

#include <vector>

#include <N_LAS_BlockVector.h>
#include <N_LAS_Vector.h>
#include <N_LAS_TpetraHelpers.h>
#include <N_PDS_fwd.h>

#include <Kokkos_Core.hpp>
#include <Tpetra_KokkosCompat_ClassicNodeAPI_Wrapper.hpp>
#include <Teuchos_RCP.hpp>
#include <Tpetra_MultiVector.hpp>

namespace Xyce {
namespace Linear {

// Tpetra type traits for Xyce
using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraMultiVector = Tpetra::MultiVector<Scalar, LO, GO, Node>;

class TpetraBlockVector : public BlockVector, public TpetraVectorAccess
{
 public:
  TpetraBlockVector( int numBlocks,
               const Teuchos::RCP<const Parallel::ParMap> & globalMap,
               const Teuchos::RCP<const Parallel::ParMap> & subBlockMap,
               int augmentRows = 0 );

  TpetraBlockVector( int blockSize,
               const Teuchos::RCP<const Parallel::ParMap> & globalMap,
               int augmentRows = 0 );

  TpetraBlockVector( const Vector * right, int blockSize );

  virtual ~TpetraBlockVector();

  BlockVector & operator=(const BlockVector & right) override;
  BlockVector & operator=(const Vector & right) override;

  Vector* cloneVector() const;
  Vector* cloneCopyVector() const;

  MultiVector* clone() const { return cloneVector(); }
  MultiVector* cloneCopy() const { return cloneCopyVector(); }

  const Vector* getVectorView(int index) const;
  Vector* getNonConstVectorView(int index);
  const Vector* getVectorViewAssembled(int index) const { return getVectorView( index ); }
  Vector* getNonConstVectorViewAssembled(int index) { return getNonConstVectorView( index ); }

  Vector & block( int Loc ) const { return *blocks_[Loc]; }

  int blockSize() const { return globalBlockSize_; }
  int blockCount() const { return numBlocks_; }
  int startBlock() const { return startBlock_; }
  int endBlock() const { return endBlock_; }

  double * operator() (int row_lid, int col_lid);
  const double * operator() (int row_lid, int col_lid) const;

  double & operator[] (int index);
  const double & operator[] (int index) const;

  double dotProduct( const Vector & y ) const;
  void dotProduct(const MultiVector & y, std::vector<double>& d) const;

  void scale(const double a);
  void multiply(const MultiVector & x);
  void update(double a, const MultiVector & A, double s = 1.0);
  void update(double a, const MultiVector & A, double b, const MultiVector & B, double s = 1.0);

  int lpNorm(const int p, double * result) const;
  int wRMSNorm(const MultiVector & weights, double * result) const;
  int infNorm(double * result, int * index = 0) const;
  int wMaxNorm(const MultiVector & weights, double * result, int * index = 0) const;

  void random() { aMultiVector_->randomize(); }

  void putScalar(const double scalar);
  void addScalar(const double scalar);
  void absValue(const MultiVector & A);
  void reciprocal(const MultiVector & A);

  int globalLength() const { return aMultiVector_->getGlobalLength(); }
  int localLength() const { return aMultiVector_->getLocalLength(); }
  int numVectors() const { return 1; }
  int externVectorSize() const { return 0; }

  const Parallel::ParMap * blockPmap() const { return newBlockMap_.get(); }

  void writeToFile( const char * filename, bool useLIDs=false, bool mmFormat=false ) const;

  const double & getElementByGlobalIndex(const long long & global_index, const int & vec_index = 0) const;
  bool setElementByGlobalIndex(const long long & global_index, const double & val, const int & vec_index = 0);
  bool sumElementByGlobalIndex(const long long & global_index, const double & val, const int & vec_index = 0);

  bool vectorImport(const MultiVector * vec, Importer * importer) { return true; }
  bool importOverlap() { return true; }

  void clearExternVectorMap() {}
  void addElementToExternVectorMap(const long long & global_index, const double & value) {}

  const Parallel::ParMap * pmap() const { return parallelMap_; }
  const Parallel::ParMap * omap() const { return parallelMap_; }
  const Parallel::Communicator* pdsComm() const { return pdsComm_.get(); }

  TpetraMultiVector & tpetraObj() { return *aMultiVector_; }
  const TpetraMultiVector & tpetraObj() const { return *aMultiVector_; }
  TpetraMultiVector & tpetraOverlapObj() { return *aMultiVector_; }
  const TpetraMultiVector & tpetraOverlapObj() const { return *aMultiVector_; }

  void fillComplete() {}

  void print(std::ostream &os) const;

 private:
  const Parallel::ParMap* parallelMap_;
  TpetraMultiVector * aMultiVector_;
  bool vecOwned_, mapOwned_;
  Teuchos::RCP<const Parallel::Communicator> pdsComm_;
  double groundNode_;

  bool blocksViewGlobalVec_;
  int globalBlockSize_;
  int localBlockSize_;
  int overlapBlockSize_;
  int numBlocks_;
  int augmentCount_;
  int startBlock_, endBlock_;

  Teuchos::RCP<const Parallel::ParMap> newBlockMap_;
  std::vector<Teuchos::RCP<Vector> > blocks_;
};

// Inline methods
inline double * TpetraBlockVector::operator() (int row_lid, int col_lid)
{
  if (aMultiVector_->getLocalLength() && (row_lid >= 0 && col_lid >= 0))
    return aMultiVector_->getDataNonConst(col_lid).getRawPtr() + row_lid;
  else
    return &groundNode_;
}

inline const double * TpetraBlockVector::operator() (int row_lid, int col_lid) const
{
  if (aMultiVector_->getLocalLength() && (row_lid >= 0 && col_lid >= 0))
    return aMultiVector_->getData(col_lid).getRawPtr() + row_lid;
  else
    return &groundNode_;
}

inline double & TpetraBlockVector::operator[] (int index)
{
  if (index >= 0)
    return aMultiVector_->getDataNonConst(0)[index];
  else
    return groundNode_;
}

inline const double & TpetraBlockVector::operator[] (int index) const
{
  if (index >= 0)
    return aMultiVector_->getData(0)[index];
  else
    return groundNode_;
}

inline void TpetraBlockVector::addScalar(const double scalar)
{
  int length = localLength();
  for (int j = 0; j < length; ++j)
    (*this)[j] += scalar;
}

} // namespace Linear
} // namespace Xyce

#endif
