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

#include <Xyce_config.h>

// ---------- Standard Includes ----------

#ifdef Xyce_PARALLEL_MPI
 #include <mpi.h>
#endif

#ifdef HAVE_UNISTD_H
#include <unistd.h>
#endif

// ----------   Xyce Includes   ----------

#include <N_PDS_TpetraMPIComm.h>

#include <N_ERH_ErrorMgr.h>
#include <N_UTL_FeatureTest.h>

// ---------- Trilinos Includes ----------

#include <Teuchos_RCP.hpp>
#include <Teuchos_DefaultMpiComm.hpp>

using Xyce::DEBUG_PARALLEL;

namespace Xyce {
namespace Parallel {

#ifdef Xyce_PARALLEL_MPI
using TeuchosMpiComm = Teuchos::MpiComm<int>;
#endif

TpetraMPIComm::TpetraMPIComm( int iargs,
                              char * cargs[] )
  :
  isSerial_(false)
#ifdef Xyce_PARALLEL_MPI
  ,
  mpiCommOwned_(true)
#endif
{
#ifdef Xyce_PARALLEL_MPI
  createMPIComm( iargs, cargs );
  teuchosComm_ = Teuchos::rcp(new TeuchosMpiComm(mpiComm_));
#else
  // Serial mode - create a Teuchos SerialComm (not used for MPI operations)
  // This is handled by the SerialComm class, not MPI
#endif
}

#ifdef Xyce_PARALLEL_MPI
TpetraMPIComm::TpetraMPIComm( MPI_Comm comm )
  :
  isSerial_(false),
  mpiCommOwned_(false)
{
  mpiComm_ = comm;
  teuchosComm_ = Teuchos::rcp(new TeuchosMpiComm(mpiComm_));
}
#endif

TpetraMPIComm::TpetraMPIComm(const TpetraMPIComm &right)
  :
  isSerial_(right.isSerial_)
#ifdef Xyce_PARALLEL_MPI
  ,
  teuchosComm_(right.teuchosComm_),
  mpiCommOwned_(false),
  mpiComm_(right.mpiComm_)
#endif
{
}

Xyce::Parallel::Machine TpetraMPIComm::comm() const 
{
#ifdef Xyce_PARALLEL_MPI
  return mpiComm_;
#else
  return 0;
#endif
}
    
TpetraMPIComm::~TpetraMPIComm()
{
#ifdef Xyce_PARALLEL_MPI
  if( mpiCommOwned_ )
    MPI_Finalize();
#endif
}

int TpetraMPIComm::numProc() const
{
  int size = 1;
#ifdef Xyce_PARALLEL_MPI
  if (MPI_SUCCESS != MPI_Comm_size(mpiComm_, &size) )
    Xyce::Report::DevelFatal0().in("TpetraMPIComm::numProc")
      << "MPI_Comm_size failed.";
#endif
  return size;
}

int TpetraMPIComm::procID() const
{
  int id = 0;
#ifdef Xyce_PARALLEL_MPI
  if (MPI_SUCCESS != MPI_Comm_rank(mpiComm_, &id) )
    Xyce::Report::DevelFatal0().in("TpetraMPIComm::procID")
      << "MPI_Comm_rank failed.";
#endif
  return id;
}

bool TpetraMPIComm::scanSum( const double * vals, double * sums,
    const int & count ) const
{
#ifdef Xyce_PARALLEL_MPI
  if(vals == nullptr && count > 0) { return false; }
  if(sums == nullptr && count > 0) { return false; }
  return ( MPI_Scan(const_cast<double *>(vals), sums, const_cast<int &>(count), MPI_DOUBLE, MPI_SUM, mpiComm_) == 0 );
#else
  return false;
#endif
}

bool TpetraMPIComm::sumAll( const double * vals, double * sums,
    const int & count ) const
{
#ifdef Xyce_PARALLEL_MPI
  if(vals == nullptr && count > 0) { return false; }
  if(sums == nullptr && count > 0) { return false; }
  return ( MPI_Allreduce(const_cast<double *>(vals), sums, const_cast<int &>(count), MPI_DOUBLE, MPI_SUM, mpiComm_) == 0 );
#else
  return false;
#endif
}

bool TpetraMPIComm::maxAll( const double * vals, double * maxs,
    const int & count ) const
{
#ifdef Xyce_PARALLEL_MPI
  if(vals == nullptr && count > 0) { return false; }
  if(maxs == nullptr && count > 0) { return false; }
  return ( MPI_Allreduce(const_cast<double *>(vals), maxs, const_cast<int &>(count), MPI_DOUBLE, MPI_MAX, mpiComm_) == 0 );
#else
  return false;
#endif
}

bool TpetraMPIComm::minAll( const double * vals, double * mins,
    const int & count ) const
{
#ifdef Xyce_PARALLEL_MPI
  if(vals == nullptr && count > 0) { return false; }
  if(mins == nullptr && count > 0) { return false; }
  return ( MPI_Allreduce(const_cast<double *>(vals), mins, const_cast<int &>(count), MPI_DOUBLE, MPI_MIN, mpiComm_) == 0 );
#else
  return false;
#endif
}

bool TpetraMPIComm::scanSum( const int * vals, int * sums,
    const int & count ) const
{
#ifdef Xyce_PARALLEL_MPI
  if(vals == nullptr && count > 0) { return false; }
  if(sums == nullptr && count > 0) { return false; }
  return ( MPI_Scan(const_cast<int *>(vals), sums, const_cast<int &>(count), MPI_INT, MPI_SUM, mpiComm_) == 0 );
#else
  return false;
#endif
}

bool TpetraMPIComm::sumAll( const int * vals, int * sums,
    const int & count ) const
{
#ifdef Xyce_PARALLEL_MPI
  if(vals == nullptr && count > 0) { return false; }
  if(sums == nullptr && count > 0) { return false; }
  return ( MPI_Allreduce(const_cast<int *>(vals), sums, const_cast<int &>(count), MPI_INT, MPI_SUM, mpiComm_) == 0 );
#else
  return false;
#endif
}

bool TpetraMPIComm::maxAll( const int * vals, int * maxs,
    const int & count ) const
{
#ifdef Xyce_PARALLEL_MPI
  if(vals == nullptr && count > 0) { return false; }
  if(maxs == nullptr && count > 0) { return false; }
  return ( MPI_Allreduce(const_cast<int *>(vals), maxs, const_cast<int &>(count), MPI_INT, MPI_MAX, mpiComm_) == 0 );
#else
  return false;
#endif
}

bool TpetraMPIComm::minAll( const int * vals, int * mins,
    const int & count ) const
{
#ifdef Xyce_PARALLEL_MPI
  if(vals == nullptr && count > 0) { return false; }
  if(mins == nullptr && count > 0) { return false; }
  return ( MPI_Allreduce(const_cast<int *>(vals), mins, const_cast<int &>(count), MPI_INT, MPI_MIN, mpiComm_) == 0 );
#else
  return false;
#endif
}

bool TpetraMPIComm::sumAll( const long long * vals, long long * sums,
    const int & count ) const
{
#ifdef Xyce_PARALLEL_MPI
  if(vals == nullptr && count > 0) { return false; }
  if(sums == nullptr && count > 0) { return false; }
  return ( MPI_Allreduce(const_cast<long long *>(vals), sums, const_cast<int &>(count), MPI_LONG_LONG_INT, MPI_SUM, mpiComm_) == 0 );
#else
  return false;
#endif
}

bool TpetraMPIComm::maxAll( const long long * vals, long long * maxs,
    const int & count ) const
{
#ifdef Xyce_PARALLEL_MPI
  if(vals == nullptr && count > 0) { return false; }
  if(maxs == nullptr && count > 0) { return false; }
  return ( MPI_Allreduce(const_cast<long long *>(vals), maxs, const_cast<int &>(count), MPI_LONG_LONG_INT, MPI_MAX, mpiComm_) == 0 );
#else
  return false;
#endif
}

bool TpetraMPIComm::minAll( const long long * vals, long long * mins,
    const int & count ) const
{
#ifdef Xyce_PARALLEL_MPI
  if(vals == nullptr && count > 0) { return false; }
  if(mins == nullptr && count > 0) { return false; }
  return ( MPI_Allreduce(const_cast<long long *>(vals), mins, const_cast<int &>(count), MPI_LONG_LONG_INT, MPI_MIN, mpiComm_) == 0 );
#else
  return false;
#endif
}

bool TpetraMPIComm::bcast( int * val, const int & count, const int & root ) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Bcast( val, const_cast<int &> (count), MPI_INT,
             const_cast<int &> (root), mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::bcast( char * val, const int & count, const int & root ) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Bcast( val, const_cast<int &> (count), MPI_CHAR,
             const_cast<int &> (root), mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::bcast( double * val, const int & count, const int & root ) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Bcast( val, const_cast<int &> (count), MPI_DOUBLE,
             const_cast<int &> (root), mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::send( const int * val, const int & count, const int & dest) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Send( const_cast<int *> (val), const_cast<int &> (count), MPI_INT,
            const_cast<int &> (dest), 0, mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::send( const long * val, const int & count, const int & dest) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Send( const_cast<long *> (val), const_cast<int &> (count), MPI_LONG,
            const_cast<int &> (dest), 0, mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::send( const long long * val, const int & count, const int & dest) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Send( const_cast<long long *> (val), const_cast<int &> (count), MPI_LONG_LONG_INT,
            const_cast<int &> (dest), 0, mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::send( const char * val, const int & count, const int & dest) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Send( const_cast<char *> (val), const_cast<int &> (count), MPI_CHAR,
            const_cast<int &> (dest), 0, mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::send( const double * val, const int & count, const int & dest) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Send( const_cast<double *> (val), const_cast<int &> (count), MPI_DOUBLE,
            const_cast<int &> (dest), 0, mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::recv( int * val, const int & count, const int & src ) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Recv( val, const_cast<int &> (count), MPI_INT, const_cast<int &> (src),
            0, mpiComm_, &status_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::recv( long * val, const int & count, const int & src ) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Recv( val, const_cast<int &> (count), MPI_LONG, const_cast<int &> (src),
            0, mpiComm_, &status_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::recv( long long * val, const int & count, const int & src ) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Recv( val, const_cast<int &> (count), MPI_LONG_LONG_INT, const_cast<int &> (src),
            0, mpiComm_, &status_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::recv( char * val, const int & count, const int & src ) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Recv( val, const_cast<int &> (count), MPI_CHAR, const_cast<int &> (src),
            0, mpiComm_, &status_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::recv( double * val, const int & count, const int & src ) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Recv( val, const_cast<int &> (count), MPI_DOUBLE, const_cast<int &> (src),
            0, mpiComm_, &status_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::rSend( const int * val, const int & count, const int & dest) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Rsend( const_cast<int *> (val), const_cast<int &> (count), MPI_INT,
             const_cast<int &> (dest), 0, mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::rSend( const char * val, const int & count, const int & dest) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Rsend( const_cast<char *> (val), const_cast<int &> (count), MPI_CHAR,
             const_cast<int &> (dest), 0, mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::rSend( const double * val, const int & count, const int & dest) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Rsend( const_cast<double *> (val), const_cast<int &> (count), MPI_DOUBLE,
             const_cast<int &> (dest), 0, mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::iRecv( int * val, const int & count, const int & src ) const
{
#ifdef Xyce_PARALLEL_MPI
  request_.push_front( MPI_Request() );
  MPI_Irecv( val, const_cast<int &> (count), MPI_INT, const_cast<int &> (src),
             0, mpiComm_, &request_.front() );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::iRecv( char * val, const int & count, const int & src ) const
{
#ifdef Xyce_PARALLEL_MPI
  request_.push_front( MPI_Request() );
  MPI_Irecv( val, const_cast<int &> (count), MPI_CHAR, const_cast<int &> (src),
             0, mpiComm_, &request_.front() );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::iRecv( double * val, const int & count, const int & src ) const
{
#ifdef Xyce_PARALLEL_MPI
  request_.push_front( MPI_Request() );
  MPI_Irecv( val, const_cast<int &> (count), MPI_DOUBLE, const_cast<int &> (src),
             0, mpiComm_, &request_.front() );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::waitAll()
{
#ifdef Xyce_PARALLEL_MPI
  std::list<MPI_Request>::iterator r=request_.begin();
  std::list<MPI_Request>::iterator r_end = request_.end();

  for ( ; r!=r_end ; ++r)
  {
    MPI_Wait( &(*r), &status_ );
  }
  request_.clear();

  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::pack( const int * val, const int count, char * buf,
		const int size, int & pos ) const
{
#ifdef Xyce_PARALLEL_MPI
  if (DEBUG_PARALLEL)
    MPI_Comm_set_errhandler(mpiComm_, MPI_ERRORS_RETURN);

  int err=MPI_SUCCESS;
  err = MPI_Pack( const_cast<int *> (val), count, MPI_INT,
                  buf, size, &pos, mpiComm_ );
  if (DEBUG_PARALLEL && err != MPI_SUCCESS)
  {
    std::cerr << "Processor " << procID() << " encountered an error ("<< err << ") calling MPI_Pack on an MPI_INT" << std::endl;
    std::cerr << "count = " << count << ", pos = "<< pos << ", size = " << size << std::endl;
    char error_string[BUFSIZ];
    int length_of_error_string;

    std::cerr << "Packing array: ";
    for (int i=0; i<count; i++)
      std::cerr << val[i];
    std::cerr << std::endl;
    MPI_Error_string(err, error_string, &length_of_error_string);
    fprintf(stderr, "%3d: %s\n", procID(), error_string);
    return false;
  }

  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::pack( const char * val, const int count, char * buf,
		const int size, int & pos ) const
{
#ifdef Xyce_PARALLEL_MPI
  if (DEBUG_PARALLEL)
    MPI_Comm_set_errhandler(mpiComm_, MPI_ERRORS_RETURN);

  int err=MPI_SUCCESS;
  err = MPI_Pack( const_cast<char *> (val), count, MPI_CHAR,
                buf, size, &pos, mpiComm_ );
  if (DEBUG_PARALLEL && err != MPI_SUCCESS)
  {
    std::cerr << "Processor " << procID() << " encountered an error (" << err << ") calling MPI_Pack on an MPI_CHAR" << std::endl;
    std::cerr << "count = " << count << ", pos = "<< pos << ", size = " << size << std::endl;
    char error_string[BUFSIZ];
    int length_of_error_string;

    std::cerr << "Packing array: ";
    for (int i=0; i<count; i++)
      std::cerr << val[i];
    std::cerr << std::endl;
    MPI_Error_string(err, error_string, &length_of_error_string);
    for (int i=0; i<count; i++)
      std::cerr << val[i];
    std::cerr << std::endl;
    fprintf(stderr, "%3d: %s\n", procID(), error_string);
    return false;
  }

  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::pack( const double * val, const int count, char * buf,
		const int size, int & pos ) const
{
#ifdef Xyce_PARALLEL_MPI
  if (DEBUG_PARALLEL)
    MPI_Comm_set_errhandler(mpiComm_, MPI_ERRORS_RETURN);

  int err=MPI_SUCCESS;
  err = MPI_Pack( const_cast<double *> (val), count, MPI_DOUBLE,
                buf, size, &pos, mpiComm_ );
  if (DEBUG_PARALLEL && err != MPI_SUCCESS)
  {
    std::cerr << "Processor " << procID() << " encountered an error (" << err << ") calling MPI_Pack on an MPI_DOUBLE" << std::endl;
    std::cerr << "count = " << count << ", pos = "<< pos << ", size = " << size << std::endl;
    char error_string[BUFSIZ];
    int length_of_error_string;

    std::cerr << "Packing array: ";
    for (int i=0; i<count; i++)
      std::cerr << val[i];
    std::cerr << std::endl;
    MPI_Error_string(err, error_string, &length_of_error_string);
    fprintf(stderr, "%3d: %s\n", procID(), error_string);
    return false;
  }

  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::pack( const long * val, const int count, char * buf,
                const int size, int & pos ) const
{
#ifdef Xyce_PARALLEL_MPI
  if (DEBUG_PARALLEL)
    MPI_Comm_set_errhandler(mpiComm_, MPI_ERRORS_RETURN);
  
  int err=MPI_SUCCESS;
  err = MPI_Pack( const_cast<long *> (val), count, MPI_LONG,
                buf, size, &pos, mpiComm_ );
  if (DEBUG_PARALLEL && err != MPI_SUCCESS)
  { 
    std::cerr << "Processor " << procID() << " encountered an error ("<< err << ") calling MPI_Pack on an MPI_LONG_INT" << std::endl;
    std::cerr << "count = " << count << ", pos = "<< pos << ", size = " << size << std::endl;
    char error_string[BUFSIZ];
    int length_of_error_string;
    
    std::cerr << "Packing array: ";
    for (int i=0; i<count; i++)
      std::cerr << val[i];
    std::cerr << std::endl;
    MPI_Error_string(err, error_string, &length_of_error_string);
    fprintf(stderr, "%3d: %s\n", procID(), error_string);
    return false;
  }
  
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::pack( const long long * val, const int count, char * buf,
                const int size, int & pos ) const
{
#ifdef Xyce_PARALLEL_MPI
  if (DEBUG_PARALLEL)
    MPI_Comm_set_errhandler(mpiComm_, MPI_ERRORS_RETURN);
  
  int err=MPI_SUCCESS;
  err = MPI_Pack( const_cast<long long *> (val), count, MPI_LONG_LONG_INT,
                buf, size, &pos, mpiComm_ );
  if (DEBUG_PARALLEL && err != MPI_SUCCESS)
  { 
    std::cerr << "Processor " << procID() << " encountered an error ("<< err << ") calling MPI_Pack on an MPI_LONG_LONG_INT" << std::endl;
    std::cerr << "count = " << count << ", pos = "<< pos << ", size = " << size << std::endl;
    char error_string[BUFSIZ];
    int length_of_error_string;
    
    std::cerr << "Packing array: ";
    for (int i=0; i<count; i++)
      std::cerr << val[i];
    std::cerr << std::endl;
    MPI_Error_string(err, error_string, &length_of_error_string);
    fprintf(stderr, "%3d: %s\n", procID(), error_string);
    return false;
  }
  
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::unpack( const char * buf, const int size, int & pos,
		int * val, const int count ) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Unpack( const_cast<char *> (buf), size, &pos, val,
                count, MPI_INT, mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::unpack( const char * buf, const int size, int & pos,
		char * val, const int count ) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Unpack( const_cast<char *> (buf), size, &pos, val,
                count, MPI_CHAR, mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::unpack( const char * buf, const int size, int & pos,
		double * val, const int count ) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Unpack( const_cast<char *> (buf), size, &pos, val,
                count, MPI_DOUBLE, mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::unpack( const char * buf, const int size, int & pos,
                long * val, const int count ) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Unpack( const_cast<char *> (buf), size, &pos, val,
                count, MPI_LONG, mpiComm_ );
  return true;
#else
  return false;
#endif
}

bool TpetraMPIComm::unpack( const char * buf, const int size, int & pos,
                long long * val, const int count ) const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Unpack( const_cast<char *> (buf), size, &pos, val,
                count, MPI_LONG_LONG_INT, mpiComm_ );
  return true;
#else
  return false;
#endif
}

void TpetraMPIComm::barrier() const
{
#ifdef Xyce_PARALLEL_MPI
  MPI_Barrier( mpiComm_ );
#endif
}

#ifdef Xyce_PARALLEL_MPI
void TpetraMPIComm::createMPIComm( int iargs, char * cargs[] )
{
  mpiCommOwned_ = true;  
  mpiComm_ = MPI_COMM_WORLD;

#ifdef HAVE_UNISTD_H
  const int maxPathLen = 4096;
  char originalCWD[maxPathLen];
  char * getcwdRV1 = getcwd( originalCWD, maxPathLen );

  int initialized = false;
  MPI_Initialized(&initialized);
 
  if ( !initialized )
  {
    if ( MPI_SUCCESS != MPI_Init( &iargs, &cargs ) )
      Xyce::Report::DevelFatal().in("TpetraMPIComm::TpetraMPIComm")
        << "TpetraMPIComm::initMPI - MPI_Init failed.";
  }
  else
  {
    mpiCommOwned_ = false;
  }

  char currentCWD[maxPathLen];
  char * getcwdRV2 = getcwd( currentCWD, maxPathLen );

  if( (getcwdRV1 != NULL) && (getcwdRV2 != NULL) )
  {
    if( strcmp( originalCWD, currentCWD ) != 0 )
    {
      if( chdir( originalCWD ) != 0 )
      {
        Xyce::Report::UserWarning()
          << "Resetting working directory failed.  Trying to continue.";
      }
    }
  }
  else
  {
    Xyce::Report::UserWarning()
      << "Could not get working directory.  Trying to continue.";
  }
#endif
 
  if (Xyce::DAKOTA)
  {
    int procPerProblem = 0;
    for( int i=0; i<iargs; i++ )
    {
      std::string anArg( cargs[i] );
      if( anArg.compare( "-ppp" ) == 0 )
      {
        i++;
        int nextI = i;
        if( nextI < iargs )
        {
          std::string argValue( cargs[ nextI ] );
          std::stringstream iost;
          iost << argValue;
          iost >> procPerProblem;
        }
        else
        {
          Xyce::Report::UserWarning()
            << "Could not split communicator, -ppp option must be followed by a number.";
        }
        break;
      }
    }

    if( procPerProblem > 0 )
    {
      int processID = procID();
      MPI_Comm myNewMpiComm;
      Xyce::dout() << "TpetraMPIComm on procID, " << processID << ", procPerProblem = " << procPerProblem << std::endl; 
        const std::string errorMsgForSplit( "TpetraMPIComm::initMPI - MPI_Comm_split failed.");
        if( MPI_SUCCESS != MPI_Comm_split( MPI_COMM_WORLD, processID, procPerProblem, &myNewMpiComm ) )
          Xyce::Report::DevelFatal() << errorMsgForSplit;
        mpiComm_ = myNewMpiComm;
    }
  }
}
#endif

} // namespace Parallel
} // namespace Xyce
