#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../support/scoped_working_dir.hpp"

#include "MayaFlux/IO/Model/FbxSkinning.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    struct SkinningCase {
        const char* name;
        std::vector<const char*> skins; ///< The type each states, empty for none.
        bool dual;
    };

    std::string text_fbx(const SkinningCase& held)
    {
        std::string out = "; FBX 7.5.0 project file\nObjects:  {\n"
                          "\tDeformer: 9, \"SubDeformer::c\", \"Cluster\" {\n\t}\n";
        for (const char* type : held.skins) {
            out += "\tDeformer: 1, \"Deformer::s\", \"Skin\" {\n\t\tVersion: 101\n";
            if (*type != '\0') {
                out += std::string("\t\tSkinningType: \"") + type + "\"\n";
            }
            out += "\t}\n";
        }
        return out + "}\n";
    }

    /** A binary record: a number, then strings, then the records inside it. */
    struct FbxRecord {
        std::string name;
        std::vector<std::string> strings;
        std::vector<FbxRecord> children;
    };

    void append_record(std::string& out, const FbxRecord& record, bool wide)
    {
        const auto number = [](std::string& to, uint64_t value, size_t bytes) {
            to.append(reinterpret_cast<const char*>(&value), bytes);
        };
        const size_t width = wide ? 8 : 4;

        std::string properties;
        properties += 'L';
        number(properties, 7, 8);
        for (const auto& text : record.strings) {
            properties += 'S';
            number(properties, text.size(), 4);
            properties += text;
        }

        const size_t start = out.size();
        number(out, 0, width);
        number(out, record.strings.size() + 1, width);
        number(out, properties.size(), width);
        out += static_cast<char>(record.name.size());
        out += record.name;
        out += properties;
        if (!record.children.empty()) {
            for (const auto& child : record.children) {
                append_record(out, child, wide);
            }
            out.append(3 * width + 1, '\0');
        }
        const uint64_t end = out.size();
        std::memcpy(out.data() + start, &end, width);
    }

    /** As binary writers do, except that every record starts its properties with a number. */
    std::string binary_fbx(const SkinningCase& held, uint32_t version)
    {
        std::string out("Kaydara FBX Binary  \0\x1a\0", 23);
        out.append(reinterpret_cast<const char*>(&version), sizeof(version));
        const bool wide = version >= 7500;

        FbxRecord objects { .name = "Objects", .strings = {}, .children = {} };
        for (const char* type : held.skins) {
            FbxRecord skin { .name = "Deformer", .strings = { "s", "Skin" }, .children = {} };
            skin.children.push_back({ .name = "Version", .strings = {}, .children = {} });
            if (*type != '\0') {
                skin.children.push_back({ .name = "SkinningType", .strings = { type }, .children = {} });
            }
            objects.children.push_back(std::move(skin));
        }
        append_record(out, { .name = "Header", .strings = { "x" }, .children = {} }, wide);
        append_record(out, objects, wide);
        out.append(wide ? 25 : 13, '\0');
        return out;
    }

    class FbxSkinningTest : public ::testing::TestWithParam<SkinningCase> {
    protected:
        static bool states_dual(const std::string& bytes)
        {
            const auto path = (std::filesystem::current_path() / "skin.fbx").string();
            std::ofstream(path, std::ios::binary) << bytes;
            return IO::Detail::fbx_skins_are_dual_quaternion(path);
        }

        ScopedWorkingDir cwd;
    };

    TEST_P(FbxSkinningTest, OnlyATextFileWhoseEverySkinStatesDualQuaternionsSaysSo)
    {
        EXPECT_EQ(states_dual(text_fbx(GetParam())), GetParam().dual);
    }

    TEST_P(FbxSkinningTest, OnlyABinaryFileWhoseEverySkinStatesDualQuaternionsSaysSo)
    {
        for (const uint32_t version : { 7400U, 7500U }) {
            EXPECT_EQ(states_dual(binary_fbx(GetParam(), version)), GetParam().dual) << version;
        }
    }

    TEST_P(FbxSkinningTest, ABinaryFileCutShortIsReadWithoutFailing)
    {
        const auto whole = binary_fbx(GetParam(), 7500);
        for (size_t length = 0; length < whole.size(); length += 7) {
            std::ignore = states_dual(whole.substr(0, length));
        }
        EXPECT_FALSE(states_dual(whole.substr(0, 60)));
        EXPECT_FALSE(IO::Detail::fbx_skins_are_dual_quaternion("absent.fbx"));
    }

    INSTANTIATE_TEST_SUITE_P(Files, FbxSkinningTest,
        ::testing::Values(
            SkinningCase { "None", {}, false },
            SkinningCase { "Unstated", { "" }, false },
            SkinningCase { "Linear", { "Linear" }, false },
            SkinningCase { "Blend", { "Blend" }, false },
            SkinningCase { "Dual", { "DualQuaternion", "DualQuaternion" }, true },
            SkinningCase { "Mixed", { "DualQuaternion", "Linear" }, false }),
        [](const ::testing::TestParamInfo<SkinningCase>& info) { return info.param.name; });

} // namespace
} // namespace MayaFlux::Test
