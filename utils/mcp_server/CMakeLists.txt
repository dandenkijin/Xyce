# Process the template file and substitute variables natively
configure_file(
    xyce_mcp.py.in
    ${CMAKE_CURRENT_BINARY_DIR}/xyce_mcp.py
    @ONLY
)

# Install the final executable into the system binaries directory (e.g. /usr/bin)
install(
    PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/xyce_mcp.py
    DESTINATION ${CMAKE_INSTALL_BINDIR}
    RENAME xyce_mcp
)

# Install companion metadata documentation
install(
    FILES pyproject.toml README.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/xyce/mcp_server
)

