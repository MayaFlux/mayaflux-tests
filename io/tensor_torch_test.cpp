#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/log_capture.hpp"
#include "io_manager_fixture.hpp"

#include "MayaFlux/IO/Tensor/NpzFormat.hpp"
#include "MayaFlux/IO/Tensor/TensorFormat.hpp"
#include "MayaFlux/IO/Tensor/TorchFormat.hpp"
#include "MayaFlux/Kakshya/NDData/TensorConvert.hpp"
#include "MayaFlux/Kakshya/Semantic/TensorContainer.hpp"
#include "MayaFlux/Yantra/OperationSpec/OperationHelper.hpp"

#include "miniz.h"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    namespace fs = std::filesystem;

    using IO::NpzReader;
    using IO::NpzWriter;
    using IO::TensorFormatRegistry;
    using IO::TorchCheckpointReader;
    using Kakshya::TensorData;
    using Kakshya::TensorDType;
    using Kakshya::TensorSet;

    // ---------------------------------------------------------------------
    // Fixtures written by torch.save in PyTorch 2.12, as hex:
    //
    //   a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    //   state = OrderedDict(a=a, t=a.t(), row=a[1],
    //       half=torch.tensor([0.5, -1.0, 2.0], dtype=torch.float16),
    //       brain=torch.tensor([1.0, -2.0, 0.25, 3.0], dtype=torch.bfloat16),
    //       long=torch.tensor([[1, -2], [3, 1 << 40]]),
    //       mask=torch.tensor([True, False, True]),
    //       scalar=torch.tensor(2.5, dtype=torch.float64),
    //       empty=torch.zeros(0, 4))
    //   torch.save(state, "state_dict.pt")            whole file below
    //
    //   torch.save({"model": OrderedDict([("layer.weight", torch.full((2, 2), 7.0))]),
    //       "list": [torch.tensor([1.0]), torch.tensor([2.0, 3.0])],
    //       "params": {"w": torch.nn.Parameter(torch.tensor([4.0, 5.0]))},
    //       "epoch": 7, "name": "x", "lr": 0.5, "frozen": True}, "nested.pt")
    //   torch.save(torch.tensor([1.5, -2.5, 3.5]), "solo.pt")
    //   torch.save({"weight": torch.ones(2), "payload": Payload()}, "payload.pt")
    //       where Payload.__reduce__ returns (os.system, ("echo this must never run",))
    //                                                  data.pkl of each below
    //
    //   torch.save({"a": a}, "legacy.pt", _use_new_zipfile_serialization=False)
    //                                                  first 32 bytes below
    //
    // torch.save stores every entry, aligns data to 64 bytes with padding in
    // the local headers, writes data descriptors, and here a zip64 directory.
    // ---------------------------------------------------------------------

    constexpr std::string_view tensor_torch_state_dict_hex =
        "504b03040000080800000000000000000000000000000000000013000f0073746174655f646963742f646174612e706b6c46420b005a5a5a5a5a5a5a5a5a5a5a"
        "800263636f6c6c656374696f6e730a4f726465726564446963740a71002952710128580100000061710263746f7263682e5f7574696c730a5f72656275696c64"
        "5f74656e736f725f76320a71032828580700000073746f72616765710463746f7263680a466c6f617453746f726167650a710558010000003071065803000000"
        "63707571074b06747108514b004b024b038671094b034b0186710a8968002952710b74710c52710d580100000074710e6803282868046805680668074b067471"
        "0f514b004b034b028671104b014b03867111896800295271127471135271145803000000726f7771156803282868046805680668074b06747116514b034b0385"
        "71174b018571188968002952711974711a52711b580400000068616c66711c68032828680463746f7263680a48616c6653746f726167650a711d580100000031"
        "711e68074b0374711f514b004b038571204b01857121896800295271227471235271245805000000627261696e712568032828680463746f7263680a42466c6f"
        "6174313653746f726167650a7126580100000032712768074b04747128514b004b048571294b0185712a8968002952712b74712c52712d58040000006c6f6e67"
        "712e68032828680463746f7263680a4c6f6e6753746f726167650a712f580100000033713068074b04747131514b004b024b028671324b024b01867133896800"
        "2952713474713552713658040000006d61736b713768032828680463746f7263680a426f6f6c53746f726167650a7138580100000034713968074b0374713a51"
        "4b004b0385713b4b0185713c8968002952713d74713e52713f58060000007363616c6172714068032828680463746f7263680a446f75626c6553746f72616765"
        "0a7141580100000035714268074b01747143514b002929896800295271447471455271465805000000656d707479714768032828680468055801000000367148"
        "68074b00747149514b004b004b0486714a4b044b0186714b8968002952714c74714d52714e752e504b07084027c3fee7020000e7020000504b03040000080800"
        "00000000000000000000000000000000001a00110073746174655f646963742f2e666f726d61745f76657273696f6e46420d005a5a5a5a5a5a5a5a5a5a5a5a5a"
        "31504b0708b7efdc830100000001000000504b0304000008080000000000000000000000000000000000001d00340073746174655f646963742f2e73746f7261"
        "67655f616c69676e6d656e74464230005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
        "3634504b07083f7771e90200000002000000504b03040000080800000000000000000000000000000000000014003c0073746174655f646963742f627974656f"
        "72646572464238005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
        "6c6974746c65504b0708853de3190600000006000000504b03040000080800000000000000000000000000000000000011003b0073746174655f646963742f64"
        "6174612f30464237005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
        "000000000000803f0000004000004040000080400000a040504b07081790e7911800000018000000504b03040000080800000000000000000000000000000000"
        "00001100290073746174655f646963742f646174612f31464225005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
        "003800bc0040504b070800140b9a0600000006000000504b03040000080800000000000000000000000000000000000011003b0073746174655f646963742f64"
        "6174612f32464237005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
        "803f00c0803e4040504b0708e7172ec40800000008000000504b0304000008080000000000000000000000000000000000001100390073746174655f64696374"
        "2f646174612f33464235005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
        "0100000000000000feffffffffffffff03000000000000000000000000010000504b070848baebed2000000020000000504b0304000008080000000000000000"
        "000000000000000000001100210073746174655f646963742f646174612f3446421d005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
        "010001504b0708b38384890300000003000000504b03040000080800000000000000000000000000000000000011003e0073746174655f646963742f64617461"
        "2f3546423a005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
        "0000000000000440504b0708fd5b92770800000008000000504b0304000000080000000000000000000000000000000000001100390073746174655f64696374"
        "2f646174612f36464235005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
        "504b0304000008080000000000000000000000000000000000001200100073746174655f646963742f76657273696f6e46420c005a5a5a5a5a5a5a5a5a5a5a5a"
        "330a504b0708d19e67550200000002000000504b03040000080800000000000000000000000000000000000021002f0073746174655f646963742f2e64617461"
        "2f73657269616c697a6174696f6e5f696446422b005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
        "30363839353239353634373835323036353537383031313431373836353639393339313133323330504b0708f29ea92f2800000028000000504b010200000000"
        "08080000000000004027c3fee7020000e702000013000000000000000000000000000000000073746174655f646963742f646174612e706b6c504b0102000000"
        "000808000000000000b7efdc8301000000010000001a000000000000000000000000003703000073746174655f646963742f2e666f726d61745f76657273696f"
        "6e504b01020000000008080000000000003f7771e902000000020000001d000000000000000000000000009103000073746174655f646963742f2e73746f7261"
        "67655f616c69676e6d656e74504b0102000000000808000000000000853de319060000000600000014000000000000000000000000001204000073746174655f"
        "646963742f627974656f72646572504b01020000000008080000000000001790e791180000001800000011000000000000000000000000009604000073746174"
        "655f646963742f646174612f30504b010200000000080800000000000000140b9a06000000060000001100000000000000000000000000280500007374617465"
        "5f646963742f646174612f31504b0102000000000808000000000000e7172ec4080000000800000011000000000000000000000000009605000073746174655f"
        "646963742f646174612f32504b010200000000080800000000000048baebed200000002000000011000000000000000000000000001806000073746174655f64"
        "6963742f646174612f33504b0102000000000808000000000000b383848903000000030000001100000000000000000000000000b006000073746174655f6469"
        "63742f646174612f34504b0102000000000808000000000000fd5b9277080000000800000011000000000000000000000000001307000073746174655f646963"
        "742f646174612f35504b010200000000000800000000000000000000000000000000000011000000000000000000000000009807000073746174655f64696374"
        "2f646174612f36504b0102000000000808000000000000d19e6755020000000200000012000000000000000000000000000008000073746174655f646963742f"
        "76657273696f6e504b0102000000000808000000000000f29ea92f280000002800000021000000000000000000000000005208000073746174655f646963742f"
        "2e646174612f73657269616c697a6174696f6e5f6964504b06062c000000000000001e032d0000000000000000000d000000000000000d000000000000005e03"
        "000000000000f808000000000000504b060700000000560c00000000000001000000504b0506000000000d000d005e030000f80800000000";

    constexpr std::string_view tensor_torch_nested_pickle_hex =
        "80027d71002858050000006d6f64656c710163636f6c6c656374696f6e730a4f726465726564446963740a710229527103580c0000006c617965722e77656967"
        "6874710463746f7263682e5f7574696c730a5f72656275696c645f74656e736f725f76320a71052828580700000073746f72616765710663746f7263680a466c"
        "6f617453746f726167650a71075801000000307108580300000063707571094b0474710a514b004b024b0286710b4b024b0186710c8968022952710d74710e52"
        "710f7358040000006c69737471105d7111286805282868066807580100000031711268094b01747113514b004b018571144b0185711589680229527116747117"
        "5271186805282868066807580100000032711968094b0274711a514b004b0285711b4b0185711c8968022952711d74711e52711f655806000000706172616d73"
        "71207d7121580100000077712263746f7263682e5f7574696c730a5f72656275696c645f706172616d657465720a712368052828680668075801000000337124"
        "68094b02747125514b004b028571264b018571278968022952712874712952712a8868022952712b87712c52712d73580500000065706f6368712e4b07580400"
        "00006e616d65712f580100000078713058020000006c727131473fe0000000000000580600000066726f7a656e713288752e";

    constexpr std::string_view tensor_torch_solo_pickle_hex =
        "800263746f7263682e5f7574696c730a5f72656275696c645f74656e736f725f76320a71002828580700000073746f72616765710163746f7263680a466c6f61"
        "7453746f726167650a71025801000000307103580300000063707571044b03747105514b004b038571064b018571078963636f6c6c656374696f6e730a4f7264"
        "65726564446963740a71082952710974710a52710b2e";

    constexpr std::string_view tensor_torch_payload_pickle_hex =
        "80027d7100285806000000776569676874710163746f7263682e5f7574696c730a5f72656275696c645f74656e736f725f76320a71022828580700000073746f"
        "72616765710363746f7263680a466c6f617453746f726167650a71045801000000307105580300000063707571064b02747107514b004b028571084b01857109"
        "8963636f6c6c656374696f6e730a4f726465726564446963740a710a2952710b74710c52710d58070000007061796c6f6164710e63706f7369780a7379737465"
        "6d0a710f58180000006563686f2074686973206d757374206e657665722072756e7110857111527112752e";

    constexpr std::string_view tensor_torch_legacy_head_hex =
        "80028a0a6cfc9c46f9206aa850192e80024de9032e80027d7100285810000000";

    std::string tensor_torch_unhex(std::string_view hex)
    {
        std::string out(hex.size() / 2, '\0');
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = static_cast<char>(std::stoi(std::string(hex.substr(2 * i, 2)), nullptr, 16));
        return out;
    }

    std::string tensor_torch_float_bytes(std::initializer_list<float> values)
    {
        std::string out(values.size() * sizeof(float), '\0');
        size_t offset = 0;
        for (const float value : values) {
            std::memcpy(out.data() + offset, &value, sizeof(float));
            offset += sizeof(float);
        }
        return out;
    }

    template <typename T>
    std::vector<T> tensor_torch_values(const std::optional<TensorData>& tensor)
    {
        if (!tensor)
            return {};
        const auto bytes = tensor->storage();
        std::vector<T> out(bytes.size() / sizeof(T));
        std::memcpy(out.data(), bytes.data(), out.size() * sizeof(T));
        return out;
    }

    std::vector<float> tensor_torch_floats(const std::optional<TensorData>& tensor)
    {
        if (!tensor)
            return {};
        const auto view = tensor->access();
        if (!view)
            return {};
        const auto converted = Kakshya::convert_tensor(*view, TensorDType::of<float>());
        return converted ? converted->to_vector<float>().value_or(std::vector<float> {}) : std::vector<float> {};
    }

    /** The first bytes of a file, as the registry hands them to a probe. */
    std::vector<std::byte> tensor_torch_head(const std::string& path)
    {
        std::ifstream file(path, std::ios::binary);
        std::vector<std::byte> head(4096);
        file.read(reinterpret_cast<char*>(head.data()), static_cast<std::streamsize>(head.size()));
        head.resize(static_cast<size_t>(file.gcount()));
        return head;
    }

    std::vector<std::string> tensor_torch_names(const TorchCheckpointReader& reader)
    {
        std::vector<std::string> names;
        for (const auto& spec : reader.describe())
            names.push_back(spec.name);
        return names;
    }

    /**
     * A pickle whose last list holds the one before it twice, levels deep: a
     * few hundred bytes that name 2^levels paths to the first list.
     */
    std::string tensor_torch_fanout_pickle(int levels)
    {
        std::string pickle = "\x80\x02";
        pickle += "]q";
        pickle.push_back('\0');
        for (int level = 1; level <= levels; ++level) {
            pickle += "]q";
            pickle.push_back(static_cast<char>(level));
            pickle += "(h";
            pickle.push_back(static_cast<char>(level - 1));
            pickle += "h";
            pickle.push_back(static_cast<char>(level - 1));
            pickle += "e";
        }
        return pickle + ".";
    }

    using TorchEntries = std::vector<std::pair<std::string, std::string>>;

    class TensorTorchTest : public ::testing::Test {
    protected:
        void TearDown() override
        {
            for (const auto& path : m_paths) {
                std::error_code error;
                fs::remove(path, error);
            }
        }

        std::string temp_path(const std::string& suffix)
        {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            auto path = fs::temp_directory_path()
                / ("mayaflux_tensor_torch_" + std::to_string(stamp) + "_" + std::to_string(m_counter++) + suffix);
            m_paths.push_back(path);
            return path.string();
        }

        std::string write_file(const std::string& suffix, const std::string& content)
        {
            const auto path = temp_path(suffix);
            std::ofstream file(path, std::ios::binary);
            file.write(content.data(), static_cast<std::streamsize>(content.size()));
            return path;
        }

        std::string write_zip(const std::string& suffix, const TorchEntries& entries, mz_uint level = MZ_NO_COMPRESSION)
        {
            const auto path = temp_path(suffix);
            mz_zip_archive zip {};
            EXPECT_TRUE(mz_zip_writer_init_file(&zip, path.c_str(), 0));
            for (const auto& [name, content] : entries)
                EXPECT_TRUE(mz_zip_writer_add_mem(&zip, name.c_str(), content.data(), content.size(), level)) << name;
            EXPECT_TRUE(mz_zip_writer_finalize_archive(&zip));
            mz_zip_writer_end(&zip);
            return path;
        }

        std::string state_dict(const std::string& suffix = ".pt")
        {
            return write_file(suffix, tensor_torch_unhex(tensor_torch_state_dict_hex));
        }

        static TorchEntries entries_of(const std::string& path)
        {
            TorchEntries entries;
            mz_zip_archive zip {};
            if (!mz_zip_reader_init_file(&zip, path.c_str(), 0))
                return entries;
            for (mz_uint i = 0; i < mz_zip_reader_get_num_files(&zip); ++i) {
                mz_zip_archive_file_stat stat {};
                mz_zip_reader_file_stat(&zip, i, &stat);
                size_t size = 0;
                void* data = mz_zip_reader_extract_to_heap(&zip, i, &size, 0);
                entries.emplace_back(stat.m_filename, std::string(static_cast<const char*>(data), size));
                mz_free(data);
            }
            mz_zip_reader_end(&zip);
            return entries;
        }

        /** Checks every tensor of the state_dict fixture, however its archive was written. */
        static void expect_state_dict(TorchCheckpointReader& reader)
        {
            EXPECT_EQ(tensor_torch_names(reader),
                (std::vector<std::string> { "a", "t", "row", "half", "brain", "long", "mask", "scalar", "empty" }));

            const auto a = reader.read("a");
            ASSERT_TRUE(a.has_value()) << reader.get_last_error();
            EXPECT_EQ(a->spec().shape, (std::vector<uint64_t> { 2, 3 }));
            EXPECT_EQ(tensor_torch_values<float>(a), (std::vector<float> { 0, 1, 2, 3, 4, 5 }));

            const auto t = reader.read("t");
            ASSERT_TRUE(t.has_value());
            EXPECT_EQ(t->spec().shape, (std::vector<uint64_t> { 3, 2 }));
            EXPECT_TRUE(t->spec().is_contiguous());
            EXPECT_EQ(tensor_torch_values<float>(t), (std::vector<float> { 0, 3, 1, 4, 2, 5 }));

            EXPECT_EQ(tensor_torch_values<float>(reader.read("row")), (std::vector<float> { 3, 4, 5 }));

            const auto half = reader.read("half");
            ASSERT_TRUE(half.has_value());
            EXPECT_EQ(half->spec().dtype, TensorDType::float16());
            EXPECT_EQ(tensor_torch_floats(half), (std::vector<float> { 0.5F, -1.0F, 2.0F }));

            const auto brain = reader.read("brain");
            ASSERT_TRUE(brain.has_value());
            EXPECT_EQ(brain->spec().dtype, TensorDType::bfloat16());
            EXPECT_EQ(tensor_torch_floats(brain), (std::vector<float> { 1.0F, -2.0F, 0.25F, 3.0F }));

            const auto wide = reader.read("long");
            ASSERT_TRUE(wide.has_value());
            EXPECT_EQ(wide->spec().dtype, TensorDType::of<int64_t>());
            EXPECT_EQ(tensor_torch_values<int64_t>(wide), (std::vector<int64_t> { 1, -2, 3, int64_t { 1 } << 40 }));

            const auto mask = reader.read("mask");
            ASSERT_TRUE(mask.has_value());
            EXPECT_EQ(mask->spec().dtype, TensorDType::of<bool>());
            EXPECT_EQ(tensor_torch_values<uint8_t>(mask), (std::vector<uint8_t> { 1, 0, 1 }));

            const auto scalar = reader.read("scalar");
            ASSERT_TRUE(scalar.has_value());
            EXPECT_EQ(scalar->spec().rank(), 0U);
            EXPECT_EQ(tensor_torch_values<double>(scalar), (std::vector<double> { 2.5 }));

            const auto empty = reader.read("empty");
            ASSERT_TRUE(empty.has_value());
            EXPECT_EQ(empty->spec().shape, (std::vector<uint64_t> { 0, 4 }));
            EXPECT_EQ(empty->byte_size(), 0U);
        }

    private:
        std::vector<fs::path> m_paths;
        int m_counter {};
    };

    // ---------------------------------------------------------------------
    // Reading
    // ---------------------------------------------------------------------

    TEST_F(TensorTorchTest, AStateDictFromTorchSaveReadsEveryElementTypeAndView)
    {
        TorchCheckpointReader reader;
        ASSERT_TRUE(reader.open(state_dict())) << reader.get_last_error();
        expect_state_dict(reader);

        EXPECT_FALSE(reader.read("missing").has_value());
        EXPECT_NE(reader.get_last_error().find("missing"), std::string::npos);
    }

    TEST_F(TensorTorchTest, NestedCheckpointsNameTensorsByTheirPathAndKeepLeavesAsMetadata)
    {
        const auto path = write_zip(".pt", {
                                               { "nested/data.pkl", tensor_torch_unhex(tensor_torch_nested_pickle_hex) },
                                               { "nested/byteorder", "little" },
                                               { "nested/data/0", tensor_torch_float_bytes({ 7, 7, 7, 7 }) },
                                               { "nested/data/1", tensor_torch_float_bytes({ 1 }) },
                                               { "nested/data/2", tensor_torch_float_bytes({ 2, 3 }) },
                                               { "nested/data/3", tensor_torch_float_bytes({ 4, 5 }) },
                                           });
        TorchCheckpointReader reader;
        ASSERT_TRUE(reader.open(path)) << reader.get_last_error();

        EXPECT_EQ(tensor_torch_names(reader), (std::vector<std::string> { "model.layer.weight", "list.0", "list.1", "params.w" }));
        EXPECT_EQ(tensor_torch_values<float>(reader.read("params.w")), (std::vector<float> { 4, 5 }));
        EXPECT_EQ(tensor_torch_values<float>(reader.read("list.1")), (std::vector<float> { 2, 3 }));

        const auto metadata = reader.tensor_metadata();
        EXPECT_EQ(metadata.at("epoch"), "7");
        EXPECT_EQ(metadata.at("name"), "x");
        EXPECT_EQ(metadata.at("lr"), "0.5");
        EXPECT_EQ(metadata.at("frozen"), "true");

        const auto set = reader.read_tensors();
        ASSERT_TRUE(set.has_value());
        EXPECT_EQ(set->tensors.size(), 4U);
        EXPECT_TRUE(set->is_consistent());
        EXPECT_EQ(set->metadata.at("epoch"), "7");
    }

    TEST_F(TensorTorchTest, ATensorSavedOnItsOwnIsNamedAfterTheFileStem)
    {
        const auto path = write_zip(".pt", {
                                               { "solo/data.pkl", tensor_torch_unhex(tensor_torch_solo_pickle_hex) },
                                               { "solo/data/0", tensor_torch_float_bytes({ 1.5F, -2.5F, 3.5F }) },
                                           });
        TorchCheckpointReader reader;
        ASSERT_TRUE(reader.open(path)) << reader.get_last_error();

        const auto stem = fs::path(path).stem().string();
        EXPECT_EQ(tensor_torch_names(reader), (std::vector<std::string> { stem }));
        EXPECT_EQ(tensor_torch_values<float>(reader.read(stem)), (std::vector<float> { 1.5F, -2.5F, 3.5F }));
    }

    TEST_F(TensorTorchTest, CompressedArchivesAreRead)
    {
        const auto entries = entries_of(state_dict());
        ASSERT_FALSE(entries.empty());

        TorchCheckpointReader reader;
        ASSERT_TRUE(reader.open(write_zip(".pt", entries, MZ_BEST_COMPRESSION))) << reader.get_last_error();
        expect_state_dict(reader);
    }

    TEST_F(TensorTorchTest, BigEndianArchivesAreConvertedToTheHostsOrder)
    {
        const std::map<std::string, size_t> element_bytes {
            { "state_dict/data/0", 4 }, { "state_dict/data/1", 2 }, { "state_dict/data/2", 2 },
            { "state_dict/data/3", 8 }, { "state_dict/data/4", 1 }, { "state_dict/data/5", 8 },
        };
        auto entries = entries_of(state_dict());
        for (auto& [name, content] : entries) {
            if (name == "state_dict/byteorder") {
                content = "big";
            } else if (const auto width = element_bytes.find(name); width != element_bytes.end()) {
                for (size_t at = 0; at + width->second <= content.size(); at += width->second)
                    std::reverse(content.begin() + static_cast<std::ptrdiff_t>(at), content.begin() + static_cast<std::ptrdiff_t>(at + width->second));
            }
        }

        TorchCheckpointReader reader;
        ASSERT_TRUE(reader.open(write_zip(".pt", entries))) << reader.get_last_error();
        expect_state_dict(reader);
    }

    TEST_F(TensorTorchTest, OpeningAnotherCheckpointReplacesTheFirst)
    {
        const auto solo = write_zip(".pt", {
                                               { "solo/data.pkl", tensor_torch_unhex(tensor_torch_solo_pickle_hex) },
                                               { "solo/data/0", tensor_torch_float_bytes({ 1, 2, 3 }) },
                                           });
        TorchCheckpointReader reader;
        ASSERT_TRUE(reader.open(state_dict()));
        ASSERT_TRUE(reader.open(solo));
        EXPECT_EQ(reader.describe().size(), 1U);
        EXPECT_FALSE(reader.read("a").has_value());

        reader.close();
        EXPECT_FALSE(reader.is_open());
        EXPECT_FALSE(reader.read(fs::path(solo).stem().string()).has_value());
        EXPECT_NE(reader.get_last_error().find("no file is open"), std::string::npos);
    }

    TEST_F(TensorTorchTest, CheckpointTensorsReachComputeOperationsAsDoubleChannels)
    {
        TorchCheckpointReader reader;
        ASSERT_TRUE(reader.open(state_dict())) << reader.get_last_error();

        const std::vector<std::pair<std::string, std::vector<double>>> cases {
            { "t", { 0, 3, 1, 4, 2, 5 } },
            { "half", { 0.5, -1.0, 2.0 } },
            { "brain", { 1.0, -2.0, 0.25, 3.0 } },
            { "long", { 1, -2, 3, static_cast<double>(int64_t { 1 } << 40) } },
        };
        for (const auto& [name, want] : cases) {
            auto tensor = reader.read(name);
            ASSERT_TRUE(tensor.has_value()) << name;
            const auto container = std::make_shared<Kakshya::TensorContainer>(std::move(*tensor));
            const auto channels = Yantra::OperationHelper::extract_numeric_data(container);
            ASSERT_EQ(channels.size(), 1U) << name;
            EXPECT_EQ(std::vector<double>(channels[0].begin(), channels[0].end()), want) << name;
        }
    }

    // ---------------------------------------------------------------------
    // data.pkl and storages written by torch.save in PyTorch 2.15
    //
    //   types: view=torch.arange(12).reshape(3, 4).to(torch.uint16).t()[1:],
    //       u32, u64, c32=complex32, f8e4=float8_e4m3fn, f8e5=float8_e5m2
    //   odd: first, sparse, quant (qint8), meta, conj, neg, held (a tensor
    //       passed to an unknown class), keyed ({(1, 2): tensor}), last
    //   containers: default=defaultdict(list), bag=dict subclass holding
    //       another, row=list subclass, after
    // ---------------------------------------------------------------------

    constexpr std::string_view tensor_torch_types_pickle_hex =
        "80027d710028580400000076696577710163746f7263682e5f7574696c730a5f72656275696c645f74656e736f725f76330a71022828580700000073746f7261"
        "6765710363746f7263682e73746f726167650a556e747970656453746f726167650a71045801000000307105580300000063707571064b18747107514b014b03"
        "4b038671084b014b048671098963636f6c6c656374696f6e730a4f726465726564446963740a710a2952710b63746f7263680a75696e7431360a710c74710d52"
        "710e5803000000753332710f6802282868036804580100000031711068064b08747111514b004b028571124b0185711389680a2952711463746f7263680a7569"
        "6e7433320a7115747116527117580300000075363471186802282868036804580100000032711968064b1074711a514b004b0285711b4b0185711c89680a2952"
        "711d63746f7263680a75696e7436340a711e74711f527120580300000063333271216802282868036804580100000033712268064b08747123514b004b028571"
        "244b0185712589680a2952712663746f7263680a636f6d706c657833320a7127747128527129580400000066386534712a680228286803680458010000003471"
        "2b68064b0274712c514b004b0285712d4b0185712e89680a2952712f63746f7263680a666c6f6174385f65346d33666e0a713074713152713258040000006638"
        "653571336802282868036804580100000035713468064b02747135514b004b028571364b0185713789680a2952713863746f7263680a666c6f6174385f65356d"
        "320a713974713a52713b752e";

    constexpr std::array<std::string_view, 6> tensor_torch_types_storage_hex {
        "00000100020003000400050006000700080009000a000b00",
        "0100000000286bee",
        "01000000000000000000000000000040",
        "003c004000c20038",
        "38c0",
        "3844",
    };

    constexpr std::string_view tensor_torch_odd_pickle_hex =
        "80027d71002858050000006669727374710163746f7263682e5f7574696c730a5f72656275696c645f74656e736f725f76320a71022828580700000073746f72"
        "616765710363746f7263680a466c6f617453746f726167650a71045801000000307105580300000063707571064b01747107514b004b018571084b0185710989"
        "63636f6c6c656374696f6e730a4f726465726564446963740a710a2952710b74710c52710d5806000000737061727365710e63746f7263682e5f7574696c730a"
        "5f72656275696c645f7370617273655f74656e736f720a710f63746f7263682e73657269616c697a6174696f6e0a5f6765745f6c61796f75740a711058100000"
        "00746f7263682e7370617273655f636f6f71118571125271132868022828680363746f7263680a4c6f6e6753746f726167650a7114580100000031711568064b"
        "04747116514b004b024b028671174b024b0186711889680a2952711974711a52711b6802282868036804580100000032711c68064b0274711d514b004b028571"
        "1e4b0185711f89680a2952712074712152712263746f7263680a53697a650a71234b024b02867124857125527126887471278671285271295805000000717561"
        "6e74712a63746f7263682e5f7574696c730a5f72656275696c645f7174656e736f720a712b2828680363746f7263680a51496e743853746f726167650a712c58"
        "0100000033712d68064b0274712e514b004b0285712f4b0185713063746f7263680a7065725f74656e736f725f616666696e650a7131473fb999999999999a4b"
        "0087713289680a2952713374713452713558040000006d657461713663746f7263682e5f7574696c730a5f72656275696c645f6d6574615f74656e736f725f6e"
        "6f5f73746f726167650a71372863746f7263680a666c6f617433320a71384b038571394b0185713a8974713b52713c5804000000636f6e6a713d680228286803"
        "63746f7263680a436f6d706c6578466c6f617453746f726167650a713e580100000034713f68064b01747140514b004b018571414b0185714289680a29527143"
        "7d71445804000000636f6e6a7145887374714652714758030000006e656771486802282868036804580100000035714968064b0274714a514b014b0185714b4b"
        "0285714c89680a2952714d7d714e58030000006e6567714f8873747150527151580400000068656c647152635f5f6d61696e5f5f0a486f6c6465720a71536802"
        "282868036804580100000036715468064b01747155514b004b018571564b0185715789680a2952715874715952715a85715b52715c58050000006b6579656471"
        "5d7d715e4b014b0286715f6802282868036804580100000037716068064b01747161514b004b018571624b0185716389680a2952716474716552716673580400"
        "00006c61737471676802282868036804580100000038716868064b02747169514b004b0285716a4b0185716b89680a2952716c74716d52716e752e";

    constexpr std::array<std::string_view, 9> tensor_torch_odd_storage_hex {
        "0000803f",
        "0000000000000000010000000000000000000000000000000100000000000000",
        "0000803f0000803f",
        "0a14",
        "0000803f00000040",
        "0000803f00000040",
        "00001041",
        "00000041",
        "0000004000004040",
    };

    constexpr std::string_view tensor_torch_containers_pickle_hex =
        "80027d710028580700000064656661756c74710163636f6c6c656374696f6e730a64656661756c74646963740a7102635f5f6275696c74696e5f5f0a6c697374"
        "0a7103857104527105580100000077710663746f7263682e5f7574696c730a5f72656275696c645f74656e736f725f76320a71072828580700000073746f7261"
        "6765710863746f7263680a466c6f617453746f726167650a7109580100000030710a5803000000637075710b4b0274710c514b004b0285710d4b0185710e8963"
        "636f6c6c656374696f6e730a4f726465726564446963740a710f295271107471115271127358030000006261677113635f5f6d61696e5f5f0a4261670a711429"
        "81711528580100000061711668072828680868095801000000317117680b4b01747118514b004b018571194b0185711a89680f2952711b74711c52711d580100"
        "000062711e68142981711f580100000063712068072828680868095801000000327121680b4b01747122514b004b018571234b0185712489680f295271257471"
        "2652712773755803000000726f777128635f5f6d61696e5f5f0a526f770a71292981712a286807282868086809580100000033712b680b4b0174712c514b004b"
        "0185712d4b0185712e89680f2952712f74713052713168072828680868095801000000347132680b4b01747133514b004b018571344b0185713589680f295271"
        "36747137527138655805000000616674657271396807282868086809580100000035713a680b4b0174713b514b004b0185713c4b0185713d89680f2952713e74"
        "713f527140752e";

    constexpr std::array<std::string_view, 6> tensor_torch_containers_storage_hex {
        "0000803f00000040",
        "00004040",
        "00008040",
        "0000a040",
        "0000c040",
        "0000e040",
    };

    TorchEntries tensor_torch_entries(std::string_view pickle_hex, std::span<const std::string_view> storages)
    {
        TorchEntries entries { { "archive/data.pkl", tensor_torch_unhex(pickle_hex) } };
        for (size_t i = 0; i < storages.size(); ++i)
            entries.emplace_back("archive/data/" + std::to_string(i), tensor_torch_unhex(storages[i]));
        return entries;
    }

    TorchEntries tensor_torch_types()
    {
        return tensor_torch_entries(tensor_torch_types_pickle_hex, tensor_torch_types_storage_hex);
    }

    void tensor_torch_expect_types(TorchCheckpointReader& reader)
    {
        using Kind = Kakshya::TensorDTypeKind;
        EXPECT_EQ(tensor_torch_names(reader), (std::vector<std::string> { "view", "u32", "u64", "c32", "f8e4", "f8e5" }));

        const auto view = reader.read("view");
        ASSERT_TRUE(view.has_value()) << reader.get_last_error();
        EXPECT_EQ(view->spec().dtype, TensorDType::of<uint16_t>());
        EXPECT_EQ(view->spec().shape, (std::vector<uint64_t> { 3, 3 }));
        EXPECT_EQ(tensor_torch_values<uint16_t>(view), (std::vector<uint16_t> { 1, 5, 9, 2, 6, 10, 3, 7, 11 }));

        const auto u32 = reader.read("u32");
        ASSERT_TRUE(u32.has_value()) << reader.get_last_error();
        EXPECT_EQ(u32->spec().dtype, TensorDType::of<uint32_t>());
        EXPECT_EQ(tensor_torch_values<uint32_t>(u32), (std::vector<uint32_t> { 1, 4000000000U }));

        const auto u64 = reader.read("u64");
        ASSERT_TRUE(u64.has_value()) << reader.get_last_error();
        EXPECT_EQ(u64->spec().dtype, TensorDType::of<uint64_t>());
        EXPECT_EQ(tensor_torch_values<uint64_t>(u64), (std::vector<uint64_t> { 1, uint64_t { 1 } << 62 }));

        const auto c32 = reader.read("c32");
        ASSERT_TRUE(c32.has_value()) << reader.get_last_error();
        EXPECT_EQ(c32->spec().dtype, (TensorDType { .kind = Kind::COMPLEX, .bits = 32, .lanes = 1 }));
        EXPECT_EQ(tensor_torch_values<uint16_t>(c32), (std::vector<uint16_t> { 0x3c00, 0x4000, 0xc200, 0x3800 }));

        const auto e4 = reader.read("f8e4");
        ASSERT_TRUE(e4.has_value()) << reader.get_last_error();
        EXPECT_EQ(e4->spec().dtype.kind, Kind::FLOAT8_E4M3FN);
        EXPECT_EQ(tensor_torch_values<uint8_t>(e4), (std::vector<uint8_t> { 0x38, 0xc0 }));

        const auto e5 = reader.read("f8e5");
        ASSERT_TRUE(e5.has_value()) << reader.get_last_error();
        EXPECT_EQ(e5->spec().dtype.kind, Kind::FLOAT8_E5M2);
        EXPECT_EQ(tensor_torch_values<uint8_t>(e5), (std::vector<uint8_t> { 0x38, 0x44 }));
    }

    TEST_F(TensorTorchTest, ElementTypesSavedBesideUntypedStorageAreRead)
    {
        TorchCheckpointReader reader;
        ASSERT_TRUE(reader.open(write_zip(".pt", tensor_torch_types()))) << reader.get_last_error();
        tensor_torch_expect_types(reader);
    }

    TEST_F(TensorTorchTest, BigEndianUntypedStorageIsSwappedByTheTensorsElementNotTheStorages)
    {
        const std::array<size_t, 6> component_bytes { 2, 4, 8, 2, 1, 1 };
        auto entries = tensor_torch_types();
        for (size_t i = 0; i < component_bytes.size(); ++i) {
            auto& content = entries[i + 1].second;
            for (size_t at = 0; at + component_bytes[i] <= content.size(); at += component_bytes[i])
                std::reverse(content.begin() + static_cast<std::ptrdiff_t>(at), content.begin() + static_cast<std::ptrdiff_t>(at + component_bytes[i]));
        }
        entries.emplace_back("archive/byteorder", "big");

        TorchCheckpointReader reader;
        ASSERT_TRUE(reader.open(write_zip(".pt", entries))) << reader.get_last_error();
        tensor_torch_expect_types(reader);
    }

    TEST_F(TensorTorchTest, AnElementTypeThisBuildDoesNotKnowCostsOnlyItsOwnTensor)
    {
        auto entries = tensor_torch_types();
        auto& pickle = entries.front().second;
        const auto at = pickle.find("torch\nuint32\n");
        ASSERT_NE(at, std::string::npos);
        pickle.replace(at, 13, "torch\nuint3x\n");

        LogCapture::install();
        LogCapture::clear();
        TorchCheckpointReader reader;
        ASSERT_TRUE(reader.open(write_zip(".pt", entries))) << reader.get_last_error();

        EXPECT_EQ(tensor_torch_names(reader), (std::vector<std::string> { "view", "u64", "c32", "f8e4", "f8e5" }));
        EXPECT_TRUE(LogCapture::contains("skipping 'u32'"));
        EXPECT_TRUE(LogCapture::contains("torch.uint3x"));
    }

    TEST_F(TensorTorchTest, AViewReachingPastItsUntypedStorageIsRefused)
    {
        auto entries = tensor_torch_types();
        entries[1].second.resize(entries[1].second.size() - 2);

        TorchCheckpointReader reader;
        EXPECT_FALSE(reader.open(write_zip(".pt", entries)));
        EXPECT_NE(reader.get_last_error().find("past the end of its storage"), std::string::npos) << reader.get_last_error();
    }

    TEST_F(TensorTorchTest, TensorsThatCannotBeReadAreEachReportedAndTheRestStayReadable)
    {
        LogCapture::install();
        LogCapture::clear();
        TorchCheckpointReader reader;
        ASSERT_TRUE(reader.open(write_zip(".pt", tensor_torch_entries(tensor_torch_odd_pickle_hex, tensor_torch_odd_storage_hex))))
            << reader.get_last_error();

        EXPECT_EQ(tensor_torch_names(reader), (std::vector<std::string> { "first", "last" }));
        const auto set = reader.read_tensors();
        ASSERT_TRUE(set.has_value()) << reader.get_last_error();
        EXPECT_EQ(tensor_torch_values<float>(reader.read("first")), (std::vector<float> { 1 }));
        EXPECT_EQ(tensor_torch_values<float>(reader.read("last")), (std::vector<float> { 2, 3 }));
        EXPECT_FALSE(reader.read("conj").has_value());

        const std::array<std::pair<std::string_view, std::string_view>, 7> reported { {
            { "sparse", "_rebuild_sparse_tensor" },
            { "quant", "_rebuild_qtensor" },
            { "meta", "_rebuild_meta_tensor_no_storage" },
            { "conj", "conjugate bit" },
            { "neg", "negative bit" },
            { "held", "__main__.Holder" },
            { "keyed", "neither a string nor an integer" },
        } };
        const auto messages = LogCapture::messages();
        for (const auto& [name, reason] : reported) {
            const std::string quoted = "skipping '" + std::string(name) + "'";
            EXPECT_TRUE(std::ranges::any_of(messages, [&](const std::string& message) {
                return message.find(quoted) != std::string::npos && message.find(reason) != std::string::npos;
            })) << name;
        }
    }

    TEST_F(TensorTorchTest, DictionaryAndListSubclassesKeepTheirTensors)
    {
        TorchCheckpointReader reader;
        ASSERT_TRUE(reader.open(write_zip(".pt", tensor_torch_entries(tensor_torch_containers_pickle_hex, tensor_torch_containers_storage_hex))))
            << reader.get_last_error();

        EXPECT_EQ(tensor_torch_names(reader),
            (std::vector<std::string> { "default.w", "bag.a", "bag.b.c", "row.0", "row.1", "after" }));
        EXPECT_EQ(tensor_torch_values<float>(reader.read("default.w")), (std::vector<float> { 1, 2 }));
        EXPECT_EQ(tensor_torch_values<float>(reader.read("bag.b.c")), (std::vector<float> { 4 }));
        EXPECT_EQ(tensor_torch_values<float>(reader.read("row.1")), (std::vector<float> { 6 }));
        EXPECT_EQ(tensor_torch_values<float>(reader.read("after")), (std::vector<float> { 7 }));
    }

    // ---------------------------------------------------------------------
    // What the pickle cannot do
    // ---------------------------------------------------------------------

    TEST_F(TensorTorchTest, ACallableNamedInThePickleBecomesNothingAndTheTensorsRemain)
    {
        const auto path = write_zip(".pt", {
                                               { "payload/data.pkl", tensor_torch_unhex(tensor_torch_payload_pickle_hex) },
                                               { "payload/data/0", tensor_torch_float_bytes({ 1, 1 }) },
                                           });
        TorchCheckpointReader reader;
        ASSERT_TRUE(reader.open(path)) << reader.get_last_error();

        EXPECT_EQ(tensor_torch_names(reader), (std::vector<std::string> { "weight" }));
        EXPECT_EQ(tensor_torch_values<float>(reader.read("weight")), (std::vector<float> { 1, 1 }));
        EXPECT_FALSE(reader.tensor_metadata().contains("payload"));
    }

    TEST_F(TensorTorchTest, ReferencesNestedToFanOutCannotMakeOpeningExponential)
    {
        const auto path = write_zip(".pt", { { "fanout/data.pkl", tensor_torch_fanout_pickle(60) } });

        TorchCheckpointReader reader;
        const auto start = std::chrono::steady_clock::now();
        EXPECT_FALSE(reader.open(path));
        EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(30));
        EXPECT_NE(reader.get_last_error().find("paths"), std::string::npos) << reader.get_last_error();
        EXPECT_FALSE(reader.is_open());
    }

    // ---------------------------------------------------------------------
    // Refusals
    // ---------------------------------------------------------------------

    struct TensorTorchMalformedCase {
        const char* name;
        std::function<TorchEntries()> entries;
        std::string reason;
    };

    void PrintTo(const TensorTorchMalformedCase& malformed, std::ostream* out)
    {
        *out << malformed.name;
    }

    class TensorTorchMalformedTest : public TensorTorchTest,
                                     public ::testing::WithParamInterface<TensorTorchMalformedCase> { };

    INSTANTIATE_TEST_SUITE_P(Archives, TensorTorchMalformedTest,
        ::testing::Values(
            TensorTorchMalformedCase { "NoPickle", [] { return TorchEntries { { "archive/data/0", "1234" } }; }, "without a data.pkl" },
            TensorTorchMalformedCase { "MissingStorage",
                [] { return TorchEntries { { "solo/data.pkl", tensor_torch_unhex(tensor_torch_solo_pickle_hex) } }; },
                "storage '0'" },
            TensorTorchMalformedCase { "ShortStorage",
                [] { return TorchEntries { { "solo/data.pkl", tensor_torch_unhex(tensor_torch_solo_pickle_hex) }, { "solo/data/0", tensor_torch_float_bytes({ 1, 2 }) } }; },
                "past the end of its storage" },
            TensorTorchMalformedCase { "UnknownOpcode",
                [] { return TorchEntries { { "x/data.pkl", std::string("\x80\x02\x82\x01.", 5) } }; },
                "opcode 0x82" },
            TensorTorchMalformedCase { "NoStop",
                [] { return TorchEntries { { "x/data.pkl", std::string("\x80\x02]", 3) } }; },
                "before its STOP" }),
        [](const ::testing::TestParamInfo<TensorTorchMalformedCase>& info) { return std::string(info.param.name); });

    TEST_P(TensorTorchMalformedTest, OpeningFailsWithAReasonAndLeavesNothingOpen)
    {
        TorchCheckpointReader reader;
        EXPECT_FALSE(reader.open(write_zip(".pt", GetParam().entries())));
        EXPECT_NE(reader.get_last_error().find(GetParam().reason), std::string::npos) << reader.get_last_error();
        EXPECT_FALSE(reader.is_open());
        EXPECT_TRUE(reader.describe().empty());
    }

    TEST_F(TensorTorchTest, TheFormatBeforePyTorch16IsRefusedWithTheReason)
    {
        TorchCheckpointReader reader;
        EXPECT_FALSE(reader.open(write_file(".pt", tensor_torch_unhex(tensor_torch_legacy_head_hex))));
        EXPECT_NE(reader.get_last_error().find("1.6"), std::string::npos) << reader.get_last_error();
    }

    TEST_F(TensorTorchTest, TruncatedFilesAndOtherFilesAreRefused)
    {
        const auto whole = tensor_torch_unhex(tensor_torch_state_dict_hex);
        TorchCheckpointReader reader;

        EXPECT_FALSE(reader.open(write_file(".pt", whole.substr(0, 600))));
        EXPECT_FALSE(reader.get_last_error().empty());
        EXPECT_FALSE(reader.open(write_file(".pt", "")));
        EXPECT_FALSE(reader.open(write_file(".pt", "not a checkpoint")));

        TensorSet set;
        set.tensors.push_back(*TensorData::from_values<float>(std::vector<float> { 1, 2 }, { 2 }, "a"));
        const auto npz = temp_path(".npz");
        ASSERT_TRUE(NpzWriter {}.write(npz, set));
        EXPECT_FALSE(reader.open(npz));
        EXPECT_NE(reader.get_last_error().find("data.pkl"), std::string::npos);

        EXPECT_FALSE(reader.open(temp_path(".pt")));
        EXPECT_FALSE(reader.is_open());
    }

    // ---------------------------------------------------------------------
    // Registry and IOManager
    // ---------------------------------------------------------------------

    class TensorTorchRegistryTest : public TensorTorchTest {
    protected:
        void SetUp() override
        {
            NpzReader::register_with_registry();
            TorchCheckpointReader::register_with_registry();
        }
    };

    TEST_F(TensorTorchRegistryTest, CheckpointsAreFoundByContentWhateverTheExtension)
    {
        const auto& registry = TensorFormatRegistry::instance();
        for (const auto* suffix : { ".pt", ".pth", ".ckpt", ".bin", "" }) {
            const auto* format = registry.detect(state_dict(suffix));
            ASSERT_NE(format, nullptr) << suffix;
            EXPECT_EQ(format->name, "torch") << suffix;
        }

        const auto path = state_dict();
        EXPECT_TRUE(TorchCheckpointReader::probe(tensor_torch_head(path), fs::file_size(path)));
    }

    TEST_F(TensorTorchRegistryTest, OtherZipArchivesAreNotTakenForCheckpoints)
    {
        TensorSet set;
        set.tensors.push_back(*TensorData::from_values<float>(std::vector<float> { 1, 2 }, { 2 }, "a"));
        const auto npz = temp_path(".npz");
        ASSERT_TRUE(NpzWriter {}.write(npz, set));

        std::ifstream file(npz, std::ios::binary);
        const std::string bytes { std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>() };
        const auto renamed = write_file(".bin", bytes);
        EXPECT_EQ(TensorFormatRegistry::instance().detect(renamed), nullptr);

        EXPECT_FALSE(TorchCheckpointReader::probe(tensor_torch_head(npz), fs::file_size(npz)));
    }

    TEST_F(TensorTorchRegistryTest, TheFormatIsReadOnly)
    {
        const auto& registry = TensorFormatRegistry::instance();
        const auto* format = registry.find("torch");
        ASSERT_NE(format, nullptr);
        EXPECT_EQ(format->extensions, (std::vector<std::string> { "pt", "pth", "ckpt" }));
        EXPECT_TRUE(static_cast<bool>(format->make_reader));
        EXPECT_FALSE(static_cast<bool>(format->make_writer));
        EXPECT_EQ(registry.create_writer("out.pt"), nullptr);
    }

    TEST_F(TensorTorchRegistryTest, FileReaderSurfaceReportsTheFormat)
    {
        const auto path = state_dict(".bin");
        TorchCheckpointReader reader;
        EXPECT_TRUE(reader.can_read(path));
        EXPECT_TRUE(reader.can_read(temp_path(".pth")));
        EXPECT_FALSE(reader.can_read(temp_path(".npz")));

        ASSERT_TRUE(reader.open(path));
        const auto metadata = reader.get_metadata();
        ASSERT_TRUE(metadata.has_value());
        EXPECT_EQ(metadata->format, "torch");
        EXPECT_EQ(metadata->file_size, fs::file_size(path));
        EXPECT_EQ(reader.format_name(), "torch");
    }

}

class IOManagerTorchTest : public IOManagerFixture { };

TEST_F(IOManagerTorchTest, ACheckpointLoadsThroughTheManagerWithNoRegistrationByTheCaller)
{
    const auto bytes = tensor_torch_unhex(tensor_torch_state_dict_hex);
    for (const auto* name : { "weights.pt", "pytorch_model.bin" }) {
        std::ofstream(path_of(name), std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));

        const auto set = manager->load_tensors(path_of(name));
        ASSERT_TRUE(set.has_value()) << name;
        EXPECT_EQ(set->tensors.size(), 9U) << name;
        ASSERT_NE(set->find("t"), nullptr) << name;
        EXPECT_EQ(set->find("t")->to_vector<float>().value_or(std::vector<float> {}), (std::vector<float> { 0, 3, 1, 4, 2, 5 })) << name;

        const auto reader = manager->open_tensor_reader(path_of(name));
        ASSERT_NE(reader, nullptr) << name;
        EXPECT_EQ(reader->format_name(), "torch") << name;
    }
}

} // namespace MayaFlux::Test
