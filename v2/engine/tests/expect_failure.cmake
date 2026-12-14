# Runs PROGRAM with MODE and succeeds only if the program was stopped: a sanitizer report,
# a bounds-check trap or any other non-zero exit.
execute_process(COMMAND ${EMULATOR} ${PROGRAM} ${MODE} RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
if(result STREQUAL "0")
  message(FATAL_ERROR "the deliberate error '${MODE}' was not caught:\n${output}")
endif()
string(REGEX MATCH "[^\n]*(ERROR|runtime error|hardening|WARNING: ThreadSanitizer)[^\n]*" report "${output}")
message(STATUS "caught '${MODE}' (exit ${result}) ${report}")
