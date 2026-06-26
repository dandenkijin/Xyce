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

#ifndef Xyce_N_LAS_TpetraBlockMultiVector_h
#define Xyce_N_LAS_TpetraBlockMultiVector_h

#include <vector>

#include <N_LAS_BlockMultiVector.h>
#include <N_LAS_MultiVector.h>
#include <N_LAS_TpetraHelpers.h>

#include <N_PDS_fwd.h>

#include <Kokkos_Core.hpp>
#include <Tpetra_KokkosCompat_ClassicNodeAPI_Wrapper.hpp>
#include <Teuchos_RCP.hpp>
#include <Tpetra_MultiVector.hpp>

namespace Xyce {
namespace Linear {

using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraMultiVector = Tpetra::MultiVector<Scalar, LO, GO, Node>;

class TpetraBlockMultiVector : public BlockMultiVector, public TpetraVectorAccess
{
 public:
  TpetraBlockMultiVector( int numBlocks, int numVectors,
                          const Teuchos::RCP<const Parallel::ParMap> & globalMap,
                          const Teuchos::RCP<const Parallel::ParMap> & subBlockMap);

  virtual ~TpetraBlockMultiVector();

  BlockMultiVector& operator=(const BlockMultiVector& right) override;
  BlockMultiVector& operator=(const MultiVector& right) override;

  double * operator() (int row_lid, int col_lid);
  const double * operator() (int row_lid, int col_lid) const;

  MultiVector* clone() const;
  MultiVector* cloneCopy() const;

  void dotProduct(const MultiVector & y, std::vector<double>& d) const;
  void scale(const double a);
  void multiply(const MultiVector & x);
  void update(double a, const MultiVector & A, double s = 1.0);
  void update(double a, const MultiVector & A, double b, const MultiVector & B, double s = 1.0);
  int lpNorm(const int p, double * result) const;
  int infNorm(double * result, int * index = 0) const;
  int wRMSNorm(const MultiVector & weights, double * result) const;
  int wMaxNorm(const MultiVector & weights, double * result, int * index = 0) const;
  void random() { aMultiVector_->randomize(); }
  void putScalar(const double scalar);
  void addScalar(const double scalar);
  void absValue(const MultiVector & A);
  void reciprocal(const MultiVector & A);

  int globalLength() const { return aMultiVector_->getGlobalLength(); }
  int localLength() const { return aMultiVector_->getLocalLength(); }
  int numVectors() const { return aMultiVector_->getNumVectors(); }
  int externVectorSize() const { return 0; }

  bool vectorImport(const MultiVector * vec, Importer * importer);
  bool importOverlap() { return true; }

  const Vector* getVectorView(int index) const;
  Vector* getNonConstVectorView(int index);
  const Vector* getVectorViewAssembled(int index) const;
  Vector* getNonConstVectorViewAssembled(int index);

  MultiVector & block( int Loc ) const { return *blocks_[Loc]; }
  int blockSize() const { return globalBlockSize_; }
  int blockCount() const { return numBlocks_; }
  int startBlock() const { return startBlock_; }
  int endBlock() const { return endBlock_; }

  void clearExternVectorMap() {}
  void addElementToExternVectorMap(const long long & global_index, const double & value) {}

  const Parallel::ParMap * pmap() const { return parallelMap_; }
  const Parallel::ParMap * omap() const { return parallelMap_; }
  const Parallel::Communicator* pdsComm() const { return pdsComm_.get(); }

  TpetraMultiVector & tpetraObj() { return *aMultiVector_; }
  const TpetraMultiVector & tpetraObj() const { return *aMultiVector_; }
  TpetraMultiVector & tpetraOverlapObj() { return *aMultiVector_; }
  const TpetraMultiVector & tpetraOverlapObj() const { return *aMultiVector_; }

  const double & getElementByGlobalIndex(const long long & global_index, const int & vec_index = 0) const;
  bool setElementByGlobalIndex(const long long & global_index, const double & val, const int & vec_index = 0);
  bool sumElementByGlobalIndex(const long long & global_index, const double & val, const int & vec_index = 0);

  void fillComplete() {}

  const Parallel::ParMap * blockPmap() const { return subBlockMap_.get(); }

  void print(std::ostream &os) const;

  void writeToFile( const char * filename, bool useLIDs=false, bool mmFormat=false ) const;

 private:
  TpetraBlockMultiVector(const TpetraBlockMultiVector & right);

  const Parallel::ParMap* parallelMap_;
  TpetraMultiVector * aMultiVector_;
  Teuchos::RCP<const Parallel::Communicator> pdsComm_;
  bool vecOwned_, mapOwned_;
  double groundNode_;
  bool blocksViewGlobalVec_;
  int globalBlockSize_;
  int localBlockSize_;
  int numBlocks_;
  int startBlock_, endBlock_;
  Teuchos::RCP<const Parallel::ParMap> subBlockMap_;
  std::vector<Teuchos::RCP<MultiVector> > blocks_;

  void processError(const char *methodMsg, int error) const;
};

} // namespace Linear
} // namespace Xyce

#endif
