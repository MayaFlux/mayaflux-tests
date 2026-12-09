#pragma once

#include "MayaFlux/Transitive/Facet/Accessor.hpp"
#include "MayaFlux/Yantra/Workflows/Common/View/ConfigView.hpp"

/** What the tests of the views that explain their values share. */
namespace MayaFlux::Test::NoteSupport {

/** Give every value of a tree, and of the trees below it, the note "said". */
inline void note_all(AccessorTree& tree)
{
    for (auto& value : tree.values) {
        value.facets.set(Yantra::Common::ConfigNote { .text = "said" });
    }
    for (auto& below : tree.trees) {
        note_all(below);
    }
}

/** The first value of a tree, or of the first tree below it that has one. */
inline const Accessor* first_value(const AccessorTree& tree)
{
    if (!tree.values.empty()) {
        return &tree.values.front();
    }
    for (const auto& below : tree.trees) {
        if (const auto* found = first_value(below)) {
            return found;
        }
    }
    return nullptr;
}

/** How many values of a tree, and of the trees below it, carry a note. */
inline size_t noted_values(const AccessorTree& tree)
{
    size_t out = 0;
    for (const auto& value : tree.values) {
        out += value.facets.get<Yantra::Common::ConfigNote>() != nullptr ? 1U : 0U;
    }
    for (const auto& below : tree.trees) {
        out += noted_values(below);
    }
    return out;
}


} // namespace MayaFlux::Test::NoteSupport
