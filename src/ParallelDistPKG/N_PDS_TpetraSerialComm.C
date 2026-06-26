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

// ----------   Xyce Includes   ----------

#include <N_PDS_TpetraSerialComm.h>

#include <N_ERH_ErrorMgr.h>

// ---------- Trilinos Includes ----------

#include <Teuchos_RCP.hpp>
#include <Teuchos_DefaultSerialComm.hpp>

namespace Xyce {
namespace Parallel {

using TeuchosSerialComm = Teuchos::SerialComm<int>;

TpetraSerialComm::TpetraSerialComm()
  :
  isSerial_(true),
  teuchosComm_(Teuchos::rcp(new TeuchosSerialComm()))
{
}

TpetraSerialComm::TpetraSerialComm(const TpetraSerialComm &right)
  :
  isSerial_(right.isSerial_),
  teuchosComm_(right.teuchosComm_)
{
}

TpetraSerialComm::~TpetraSerialComm()
{
}

bool TpetraSerialComm::scanSum( const double * vals, double * sums,
    const int & count ) const
{
  for(int i = 0; i < count; i++) { sums[i] = vals[i]; }
  return true;
}

bool TpetraSerialComm::sumAll( const double * vals, double * sums,
    const int & count ) const
{
  for(int i = 0; i < count; i++) { sums[i] = vals[i]; }
  return true;
}

bool TpetraSerialComm::maxAll( const double * vals, double * maxs,
    const int & count ) const
{
  for(int i = 0; i < count; i++) { maxs[i] = vals[i]; }
  return true;
}

bool TpetraSerialComm::minAll( const double * vals, double * mins,
    const int & count ) const
{
  for(int i = 0; i < count; i++) { mins[i] = vals[i]; }
  return true;
}

bool TpetraSerialComm::scanSum( const int * vals, int * sums,
    const int & count ) const
{
  for(int i = 0; i < count; i++) { sums[i] = vals[i]; }
  return true;
}

bool TpetraSerialComm::sumAll( const int * vals, int * sums,
    const int & count ) const
{
  for(int i = 0; i < count; i++) { sums[i] = vals[i]; }
  return true;
}

bool TpetraSerialComm::maxAll( const int * vals, int * maxs,
    const int & count ) const
{
  for(int i = 0; i < count; i++) { maxs[i] = vals[i]; }
  return true;
}

bool TpetraSerialComm::minAll( const int * vals, int * mins,
    const int & count ) const
{
  for(int i = 0; i < count; i++) { mins[i] = vals[i]; }
  return true;
}

bool TpetraSerialComm::pack( const int * val, const int count, char * buf,
		const int size, int & pos ) const
{
  int bC = count * sizeof(int);
  memcpy( (void*)(buf+pos), (void*)(val), bC );
  pos += bC;
  return true;
}

bool TpetraSerialComm::pack( const char * val, const int count, char * buf,
		const int size, int & pos ) const
{
  int bC = count * sizeof(char);
  memcpy( (void*)(buf+pos), (void*)(val), bC );
  pos += bC;
  return true;
}

bool TpetraSerialComm::pack( const double * val, const int count, char * buf,
		const int size, int & pos ) const
{
  int bC = count * sizeof(double);
  memcpy( (void*)(buf+pos), (void*)(val), bC );
  pos += bC;
  return true;
}

bool TpetraSerialComm::pack( const long * val, const int count, char * buf,
                const int size, int & pos ) const
{
  int bC = count * sizeof(long);
  memcpy( (void*)(buf+pos), (void*)(val), bC );
  pos += bC;
  return true;
}

bool TpetraSerialComm::pack( const long long * val, const int count, char * buf,
                const int size, int & pos ) const
{
  int bC = count * sizeof(long long);
  memcpy( (void*)(buf+pos), (void*)(val), bC );
  pos += bC;
  return true;
}

bool TpetraSerialComm::unpack( const char * buf, const int size, int & pos,
		int * val, const int count ) const
{
  int bC = count * sizeof(int);
  memcpy( (void*)(val), (void*)(buf+pos), bC );
  pos += bC;
  return true;
}

bool TpetraSerialComm::unpack( const char * buf, const int size, int & pos,
		char * val, const int count ) const
{
  int bC = count * sizeof(char);
  memcpy( (void*)(val), (void*)(buf+pos), bC );
  pos += bC;
  return true;
}

bool TpetraSerialComm::unpack( const char * buf, const int size, int & pos,
		double * val, const int count ) const
{
  int bC = count * sizeof(double);
  memcpy( (void*)(val), (void*)(buf+pos), bC );
  pos += bC;
  return true;
}

bool TpetraSerialComm::unpack( const char * buf, const int size, int & pos,
                long * val, const int count ) const
{
  int bC = count * sizeof(long);
  memcpy( (void*)(val), (void*)(buf+pos), bC );
  pos += bC;
  return true;
}

bool TpetraSerialComm::unpack( const char * buf, const int size, int & pos,
                long long * val, const int count ) const
{
  int bC = count * sizeof(long long);
  memcpy( (void*)(val), (void*)(buf+pos), bC );
  pos += bC;
  return true;
}

} // namespace Parallel
} // namespace Xyce
