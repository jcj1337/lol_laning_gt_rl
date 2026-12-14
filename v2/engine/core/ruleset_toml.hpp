// Reads a ruleset from TOML text. The format is described at the top of v2/data/ruleset.toml.
//
// This function takes text, not a file name. The engine core does no file input or output:
// Python and the browser read the file and pass its contents in, so both run the same parser.
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "ruleset.hpp"

namespace lanesim {

// Returns nothing and writes the reason into `error` when the text is not valid TOML, a
// value is missing, has no provenance or source, is unknown to this engine, or fails a
// check in Ruleset::from_values.
std::optional<Ruleset> parse_ruleset(std::string_view toml_text, std::string& error);

}  // namespace lanesim
