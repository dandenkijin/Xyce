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

#ifndef Xyce_N_LAS_TpetraMultiVector_h
#define Xyce_N_LAS_TpetraMultiVector_h

// ---------- Standard Includes ----------
#include <string>
#include <map>
#include <vector>

#include <N_PDS_fwd.h>
#include <N_NLS_fwd.h>
#include <N_LAS_fwd.h>

#include <N_LAS_MultiVector.h>
#include <N_LAS_TpetraHelpers.h>

// ---------- Trilinos Includes ----------
#include <Kokkos_Core.hpp>
#include <Tpetra_KokkosCompat_ClassicNodeAPI_Wrapper.hpp>
#include <Teuchos_RCP.hpp>
#include <Tpetra_MultiVector.hpp>

using Teuchos::RCP;
using Teuchos::rcp;

namespace Xyce {
namespace Linear {

// Tpetra type traits for Xyce
using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraMultiVector = Tpetra::MultiVector<Scalar, LO, GO, Node>;
using TpetraMap = Tpetra::Map<LO, GO, Node>;
using TpetraImport = Tpetra::Import<LO, GO, Node>;
using TpetraExport = Tpetra::Export<LO, GO, Node>;

class TpetraImporter;

class TpetraMultiVecImpl : public MultiVector, public TpetraVectorAccess
{
public:
  TpetraMultiVecImpl( const Parallel::ParMap & map, int numVectors = 1 );
  TpetraMultiVecImpl( const Parallel::ParMap & map, const Parallel::ParMap & ol_map, int numVectors = 1 );
  TpetraMultiVecImpl( Tpetra::MultiVector<Scalar, LO, GO, Node> * origMV, bool isOwned );
  TpetraMultiVecImpl( Tpetra::MultiVector<Scalar, LO, GO, Node> * overlapMV, const TpetraMap& parMap, bool isOwned = true );

  TpetraMultiVecImpl( const TpetraMultiVecImpl & right );
  MultiVector & operator=(const MultiVector & right);
  virtual ~TpetraMultiVecImpl();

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
  void random();
  void putScalar(const double scalar);
  void addScalar(const double scalar);
  void absValue(const MultiVector & A);
  void reciprocal(const MultiVector & A);

  double * operator() (int row_lid, int col_lid);
  const double * operator() (int row_lid, int col_lid) const;

  const Vector* getVectorView(int index) const;
  Vector* getNonConstVectorView(int index);
  const Vector* getVectorViewAssembled(int index) const;
  Vector* getNonConstVectorViewAssembled(int index);

  int globalLength() const { return aMultiVector_->getGlobalLength(); }
  int localLength() const { return aMultiVector_->getLocalLength(); }
  int numVectors() const { return aMultiVector_->getNumVectors(); }
  int externVectorSize() const { return externVectorMap_.size(); }

  bool vectorImport(const MultiVector * vec, Importer * importer);
  bool importOverlap();

  void writeToFile( const char * filename, bool useLIDs=false, bool mmFormat=false ) const;

  const double & getElementByGlobalIndex(const long long & global_index, const int & vec_index = 0) const;
  bool setElementByGlobalIndex(const long long & global_index, const double & val, const int & vec_index = 0);
  bool sumElementByGlobalIndex(const long long & global_index, const double & val, const int & vec_index = 0);

  void clearExternVectorMap() { externVectorMap_.clear(); }
  void addElementToExternVectorMap(const long long & global_index, const double & value);

  void print(std::ostream &os) const;

  const Parallel::ParMap * pmap() const { return parallelMap_; }
  const Parallel::ParMap * omap() const { return overlapMap_; }
  const Parallel::Communicator* pdsComm() const { return pdsComm_.get(); }

  TpetraMultiVector & tpetraObj() { return *aMultiVector_; }
  const TpetraMultiVector & tpetraObj() const { return *aMultiVector_; }
  TpetraMultiVector & tpetraOverlapObj() { return *oMultiVector_; }
  const TpetraMultiVector & tpetraOverlapObj() const { return *oMultiVector_; }



  void fillComplete();

protected:
  const Parallel::ParMap* parallelMap_;
  const Parallel::ParMap* overlapMap_;

  TpetraMultiVector * aMultiVector_;
  TpetraMultiVector * oMultiVector_;

  TpetraImport * importer_;
  TpetraExport * exporter_;

  Teuchos::RCP<const Parallel::Communicator> pdsComm_;

  bool vecOwned_, mapOwned_;
  std::map<long long,double> externVectorMap_;
  double groundNode_;

  void processError(const char *methodMsg, int error) const;
};

inline void TpetraMultiVecImpl::addElementToExternVectorMap(const long long & global_index, const double & value)
{
  if (!externVectorMap_.count(global_index))
    externVectorMap_[global_index] = value;
}

} // namespace Linear
} // namespace Xyce

#endif
