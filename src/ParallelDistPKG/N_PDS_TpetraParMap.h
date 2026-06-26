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

#ifndef Xyce_N_PDS_TpetraParMap_h
#define Xyce_N_PDS_TpetraParMap_h

// ---------- Standard Includes ----------

#include <ostream>

// ----------   Xyce Includes   ----------

#include <N_PDS_fwd.h>
#include <N_PDS_ParMap.h>

// ---------- Trilinos Includes ----------

#include <Kokkos_Core.hpp>
#include <Tpetra_KokkosCompat_ClassicNodeAPI_Wrapper.hpp>
#include <Teuchos_RCP.hpp>
#include <Tpetra_Map.hpp>

namespace Xyce {
namespace Parallel {

// Tpetra type traits for Xyce
using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

//-----------------------------------------------------------------------------
// Class         : TpetraParMap
// Purpose       : Tpetra-based implementation of the parallel map data and functions.
// Special Notes :
// Creator       : Scott A. Hutchinson, SNL, Parallel Computational Sciences
// Creation Date : 03/08/00
//-----------------------------------------------------------------------------
class TpetraParMap : public ParMap
{

public:
  // Constructor which takes a Tpetra map (non-owning).
  TpetraParMap( const Teuchos::RCP<const Tpetra::Map<LO,GO,Node>> & pMap,
                const Communicator & aComm );

  // Constructor which takes a Tpetra map (with ownership flag).
  TpetraParMap( const Teuchos::RCP<const Tpetra::Map<LO,GO,Node>> & pMap,
                const Communicator & aComm,
                bool mapOwned );

  // Destructor
  virtual ~TpetraParMap();

  // Clone method
  TpetraParMap* clone() const;

private:

  // Copy constructor (private).
  TpetraParMap(const ParMap & right);

  // Assignment operator (private).
  TpetraParMap & operator=(const ParMap & right);

  // Equality operator (private).
  bool operator==(const TpetraParMap & right) const;

  // Non-equality operator (private).
  bool operator!=(const TpetraParMap & right) const;

public:

  long long numGlobalEntities() const;
  long long numLocalEntities() const;
  int indexBase() const;
  long long minMyGlobalEntity() const;
  long long maxMyGlobalEntity() const;
  long long maxGlobalEntity() const;
  int globalToLocalIndex(long long global_index) const;
  long long localToGlobalIndex(int local_index) const;

  // Accessor for the underlying Tpetra map.
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node>> & tpetraMap() const { return tpetraMap_; }

  void writeToFile(const char * filename) const;
  void print(std::ostream &os) const;

private:

  Teuchos::RCP<const Tpetra::Map<LO,GO,Node>> tpetraMap_;
  bool mapOwned_;
};

} // namespace Parallel
} // namespace Xyce

#endif
