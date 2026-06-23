
# add in subdirectories to be searched

add_subdirectory(XyceCInterface)
add_subdirectory(SimulinkInterface)

if(Xyce_ENABLE_MCP)
  add_subdirectory(mcp_server)
endif()

