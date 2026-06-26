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

#ifndef Xyce_N_PDS_TpetraMPIComm_h
#define Xyce_N_PDS_TpetraMPIComm_h

#ifdef Xyce_PARALLEL_MPI
#include <mpi.h>
#else
#include <Kokkos_Core.hpp>
#include <Tpetra_KokkosCompat_ClassicNodeAPI_Wrapper.hpp>
#include <Teuchos_SerialComm.hpp>
#endif

#include <list>
#include <N_PDS_Comm.h>
#include <N_ERH_ErrorMgr.h>

// ---------- Trilinos Includes ----------

#include <Kokkos_Core.hpp>
#include <Tpetra_KokkosCompat_ClassicNodeAPI_Wrapper.hpp>
#include <Teuchos_RCP.hpp>
#include <Teuchos_DefaultMpiComm.hpp>
#include <Tpetra_Map.hpp>

namespace Xyce {
namespace Parallel {

// Tpetra type traits for Xyce
using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

#ifdef Xyce_PARALLEL_MPI
using TeuchosMpiComm = Teuchos::MpiComm<int>;
#endif

class TpetraMPIComm : public Communicator
{

public:

  // Constructor
  TpetraMPIComm(int iargs, char * cargs[]);

#ifdef Xyce_PARALLEL_MPI
  TpetraMPIComm( MPI_Comm comm );
#endif

  //Destructor
  ~TpetraMPIComm();

  // Cloning
  Communicator* clone() const { return new TpetraMPIComm(* this); }

  Xyce::Parallel::Machine comm() const;
    
  // Get my processor ID.
  int procID() const;

  // Get the total number of processors in this communicator.
  int numProc() const;

  // Is this a serial run?
  bool isSerial() const { return isSerial_; }

  // Get the last processor flag (by default true in serial)
  bool isLastProc() const { return (procID() == (numProc()-1)); }

  // Wrappers for select MPI Scan and AllReduce operations.
  bool scanSum(const double * vals, double * sums, const int & count) const;
  bool sumAll(const double * vals, double * sums, const int & count) const;
  bool maxAll(const double * vals, double * maxs, const int & count) const;
  bool minAll(const double * vals, double * mins, const int & count) const;

  bool scanSum(const int * vals, int * sums, const int & count) const;
  bool sumAll(const int * vals, int * sums, const int & count) const;
  bool maxAll(const int * vals, int * maxs, const int & count) const;
  bool minAll(const int * vals, int * mins, const int & count) const;

  bool sumAll(const long long * vals, long long * sums, const int & count) const;
  bool maxAll(const long long * vals, long long * maxs, const int & count) const;
  bool minAll(const long long * vals, long long * mins, const int & count) const;

  // Wrapper for MPI broadcasts.
  bool bcast(int * val, const int & count, const int & root) const;
  bool bcast(char * val, const int & count, const int & root) const;
  bool bcast(double * val, const int & count, const int & root) const;

  // Wrappers for MPI Sends.
  bool send(const int * val, const int & count, const int & dest) const;
  bool send(const char * val, const int & count, const int & dest) const;
  bool send(const double * val, const int & count, const int & dest) const;
  bool send(const long * val, const int & count, const int & dest) const;
  bool send(const long long * val, const int & count, const int & dest) const;

  // Wrappers for MPI Recvs.
  bool recv(int * val, const int & count, const int & src) const;
  bool recv(char * val, const int & count, const int & src) const;
  bool recv(double * val, const int & count, const int & src) const;
  bool recv(long * val, const int & count, const int & src) const;
  bool recv(long long * val, const int & count, const int & src) const;

  // Wrappers for MPI pack and unpack functionality.
  bool rSend( const int * val, const int & count, const int & dest ) const;
  bool rSend( const char * val, const int & count, const int & dest ) const;
  bool rSend( const double * val, const int & count, const int & dest ) const;
                                                                                              
  // MPI_Irecv wrappers
  bool iRecv( int * val, const int & count, const int & src ) const;
  bool iRecv( char * val, const int & count, const int & src ) const;
  bool iRecv( double * val, const int & count, const int & src ) const;
                                                                                              
  // MPI_Waitall wrappers
  bool waitAll();
                                                                                              
  bool pack(const int * val, const int count, char * buf, const int size,
            int & pos) const;
  bool pack(const char * val, const int count, char * buf, const int size,
            int & pos) const;
  bool pack(const double * val, const int count, char * buf, const int size,
            int & pos) const;
  bool pack(const long * val, const int count, char * buf, const int size,
            int & pos) const;
  bool pack(const long long * val, const int count, char * buf, const int size,
            int & pos) const;

  bool unpack(const char * buf, const int size, int & pos, int * val,
              const int count) const;
  bool unpack(const char * buf, const int size, int & pos, char * val,
              const int count) const;
  bool unpack(const char * buf, const int size, int & pos, double * val,
              const int count) const;
  bool unpack(const char * buf, const int size, int & pos, long * val,
              const int count) const;
  bool unpack(const char * buf, const int size, int & pos, long long * val,
              const int count) const;

#ifdef Xyce_PARALLEL_MPI
  // Accessor for the Teuchos MPI comm object.
  const Teuchos::Comm<int>& teuchosComm() const override { return *teuchosComm_; }
#endif

  // Communicator Barrier function.
  void barrier() const;

private:
  
  // Copy constructor - reuse the same comm object.
  TpetraMPIComm(const TpetraMPIComm& right);

  // Serial or parallel flag - "true" implies a serial run.
  bool isSerial_;

#ifdef Xyce_PARALLEL_MPI
  // Teuchos MPI comm object — owned via RCP.
  Teuchos::RCP<const TeuchosMpiComm> teuchosComm_;

  // Raw MPI_Comm for direct MPI operations.
  bool mpiCommOwned_;
  MPI_Comm mpiComm_;

  mutable MPI_Status status_;
  mutable std::list<MPI_Request> request_;

  void createMPIComm( int iargs, char * cargs[] );
#endif

};

} // namespace Parallel
} // namespace Xyce

#endif
