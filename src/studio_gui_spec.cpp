/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Vamsi Kalagaturu
 * See LICENSE for details. */

/* Studio's gui_spec.cc, compiled with a table that reads an mjSpec through MuJoCo's C API.
 * Studio's own table reads the spec's std::string and std::vector members directly, but
 * libmujoco made them with libc++, whose layout differs from ours: that crashes. */

#include <string>
#include <vector>

#include <imgui.h>
#include <mujoco/mujoco.h>

#include "studio/ux/imgui_widgets.h"

namespace mujoco::studio {

class CApiSpecTable : public ImGui_SpecElementTable
{
  public:
    // Read-only always: an edit would land in the copies made below.
    explicit CApiSpecTable(bool) : ImGui_SpecElementTable(true) {}

    using ImGui_SpecElementTable::operator();

    void operator()(const char *label, mjString *value, const mjString *, const char *tooltip)
    {
        std::string copy = mjs_getString(value);
        ImGui_SpecElementTable::operator()(label, &copy, &copy, tooltip);
    }

    void operator()(const char *label, mjDoubleVec *value, const mjDoubleVec *, const char *tooltip)
    {
        int                 size = 0;
        const double       *data = mjs_getDouble(value, &size);
        std::vector<double> copy(data, data + size);
        ImGui_SpecElementTable::operator()(label, &copy, &copy, tooltip);
    }

    void operator()(const char *label, mjStringVec *value, const mjStringVec *, const char *tooltip)
    {
        std::vector<std::string> copy;
        while (const char *text = mjs_getInStringVec(value, static_cast<int>(copy.size())))
            copy.emplace_back(text);
        ImGui_SpecElementTable::operator()(label, &copy, &copy, tooltip);
    }

    // The C API has no getter for an mjIntVec (a tuple's objtype).
    void operator()(const char *label, mjIntVec *, const mjIntVec *, const char *tooltip)
    {
        MakeLabel(label);
        ImGui::SetItemTooltip("%s", tooltip);
        ImGui::TextDisabled("[not readable]");
    }
};

} // namespace mujoco::studio

#define ImGui_SpecElementTable CApiSpecTable
#include "studio/ux/gui_spec.cc"
