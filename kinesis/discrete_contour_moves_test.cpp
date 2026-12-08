#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Discrete/Analysis.hpp"
#include "MayaFlux/Kinesis/Discrete/Spectral.hpp"
#include "MayaFlux/Kinesis/Discrete/Transform.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    namespace D = Kinesis::Discrete;

    std::vector<double> contour_moves_sine(size_t n, double period, double amplitude = 0.5)
    {
        std::vector<double> data(n);
        for (size_t i = 0; i < n; ++i) {
            data[i] = amplitude * std::sin(2.0 * std::numbers::pi * static_cast<double>(i) / period);
        }
        return data;
    }

    /** Sign changes per neighbouring pair over [first, end). */
    double crossing_rate(const std::vector<double>& data, size_t first, size_t end)
    {
        size_t changes = 0;
        for (size_t i = first + 1; i < end; ++i) {
            changes += (data[i] >= 0.0) != (data[i - 1] >= 0.0) ? 1 : 0;
        }
        return static_cast<double>(changes) / static_cast<double>(end - first - 1);
    }

    /** Index-weighted mean of a series under gains. */
    double mean_index(const std::vector<double>& series, const std::vector<double>& gains)
    {
        double total = 0.0;
        double moment = 0.0;
        for (size_t k = 0; k < series.size(); ++k) {
            total += series[k] * gains[k];
            moment += static_cast<double>(k) * series[k] * gains[k];
        }
        return moment / total;
    }

    double sum_under(const std::vector<double>& series, const std::vector<double>& gains)
    {
        double total = 0.0;
        for (size_t k = 0; k < series.size(); ++k) {
            total += series[k] * gains[k];
        }
        return total;
    }

    std::vector<double> uneven_series(size_t n)
    {
        std::vector<double> series(n);
        for (size_t k = 0; k < n; ++k) {
            series[k] = 1.0 + 0.8 * std::sin(0.37 * static_cast<double>(k)) + 0.05 * static_cast<double>(k % 7);
        }
        return series;
    }

    /** Rows total and k - c, so a mean index of c with the total held. */
    std::pair<std::vector<double>, std::vector<double>> centroid_rows(const std::vector<double>& series, double c)
    {
        const size_t n = series.size();
        std::vector<double> rows(2 * n);
        double total = 0.0;
        for (size_t k = 0; k < n; ++k) {
            rows[k] = 1.0;
            rows[n + k] = static_cast<double>(k) - c;
            total += series[k];
        }
        return { rows, { total, 0.0 } };
    }

    TEST(KinesisExponentialTiltTest, MeetsAMeanIndexAndHoldsTheTotal)
    {
        const auto series = uneven_series(65);
        const auto [rows, targets] = centroid_rows(series, 44.0);

        const auto gains = D::exponential_tilt(series, rows, targets, 8.0);

        ASSERT_EQ(gains.size(), series.size());
        EXPECT_NEAR(mean_index(series, gains), 44.0, 1e-6);
        EXPECT_NEAR(sum_under(series, gains), targets[0], 1e-6 * targets[0]);
    }

    TEST(KinesisExponentialTiltTest, TargetsAlreadyMetLeaveEveryGainAtOne)
    {
        const auto series = uneven_series(33);
        const auto [rows, targets] = centroid_rows(series, mean_index(series, std::vector<double>(series.size(), 1.0)));

        const auto gains = D::exponential_tilt(series, rows, targets, 8.0);

        for (const double g : gains) {
            EXPECT_NEAR(g, 1.0, 1e-9);
        }
    }

    TEST(KinesisExponentialTiltTest, ATargetOutOfReachEndsAtTheBoundAndMovesTowardIt)
    {
        const auto series = uneven_series(33);
        const double before = mean_index(series, std::vector<double>(series.size(), 1.0));
        const auto [rows, targets] = centroid_rows(series, 40.0);

        const auto gains = D::exponential_tilt(series, rows, targets, 2.0);

        const double after = mean_index(series, gains);
        EXPECT_GT(after, before);
        EXPECT_LT(after, 32.0);
        for (const double g : gains) {
            ASSERT_TRUE(std::isfinite(g));
            EXPECT_LE(g, std::exp(4.0) + 1e-9) << "two rows each bounded by 2 after scaling to a largest weight of 1";
        }
    }

    TEST(KinesisExponentialTiltTest, RepeatedRowsAreSolvedTogether)
    {
        const auto series = uneven_series(17);
        auto [rows, targets] = centroid_rows(series, 11.0);
        const std::vector<double> centroid_row(rows.begin() + 17, rows.end());
        rows.insert(rows.end(), centroid_row.begin(), centroid_row.end());
        targets.push_back(0.0);

        const auto gains = D::exponential_tilt(series, rows, targets, 8.0);

        EXPECT_NEAR(mean_index(series, gains), 11.0, 1e-6);
    }

    TEST(KinesisExponentialTiltTest, NothingToWeightOrMismatchedRowsGiveGainsOfOne)
    {
        const std::vector<double> silent(9, 0.0);
        const auto [rows, targets] = centroid_rows(silent, 5.0);
        for (const double g : D::exponential_tilt(silent, rows, targets, 8.0)) {
            EXPECT_EQ(g, 1.0);
        }

        const auto series = uneven_series(9);
        const std::vector<double> short_rows(5, 1.0);
        for (const double g : D::exponential_tilt(series, short_rows, std::vector<double> { 1.0 }, 8.0)) {
            EXPECT_EQ(g, 1.0);
        }
        EXPECT_TRUE(D::exponential_tilt({}, {}, {}, 8.0).empty());
    }

    TEST(KinesisFrequencyScaleTest, ARatioOfOneGivesTheSignalBackToItsEnds)
    {
        const auto source = contour_moves_sine(20000, 37.0);

        const auto same = D::frequency_scale(source, std::vector<double>(source.size(), 1.0), 1024, 256);

        ASSERT_EQ(same.size(), source.size());
        for (size_t i = 0; i < source.size(); ++i) {
            ASSERT_NEAR(same[i], source[i], 1e-9) << "sample " << i;
        }
    }

    TEST(KinesisFrequencyScaleTest, ARatioOfTwoDoublesTheFrequencyAndKeepsTheLength)
    {
        const auto source = contour_moves_sine(20000, 64.0);

        const auto raised = D::frequency_scale(source, std::vector<double>(source.size(), 2.0), 1024, 256);

        ASSERT_EQ(raised.size(), source.size());
        EXPECT_NEAR(crossing_rate(raised, 4000, 16000), 2.0 * crossing_rate(source, 4000, 16000), 0.05 * crossing_rate(source, 4000, 16000));
    }

    TEST(KinesisFrequencyScaleTest, OnlyTheWindowsWhoseRatioIsNotOneMove)
    {
        const auto source = contour_moves_sine(24000, 64.0);
        std::vector<double> ratios(source.size(), 1.0);
        std::fill(ratios.begin() + 12000, ratios.end(), 0.5);

        const auto moved = D::frequency_scale(source, ratios, 1024, 256);

        EXPECT_NEAR(crossing_rate(moved, 2000, 10000), crossing_rate(source, 2000, 10000), 1e-3);
        EXPECT_NEAR(crossing_rate(moved, 14000, 22000), 0.5 * crossing_rate(source, 14000, 22000), 0.05 * crossing_rate(source, 14000, 22000));
        EXPECT_TRUE(D::frequency_scale({}, {}, 1024, 256).empty());
    }

    TEST(KinesisResampledOverlapAddTest, ARatioOfOneOrNoRatiosGiveTheSignalBack)
    {
        const auto source = contour_moves_sine(5000, 41.0);

        const auto same = D::resampled_overlap_add(source, std::vector<double>(source.size(), 1.0), 512, 128);
        const auto unrated = D::resampled_overlap_add(source, {}, 512, 128);

        ASSERT_EQ(same.size(), source.size());
        for (size_t i = 0; i < source.size(); ++i) {
            ASSERT_NEAR(same[i], source[i], 1e-12) << "sample " << i;
            ASSERT_NEAR(unrated[i], source[i], 1e-12) << "sample " << i;
        }
    }

    TEST(KinesisResampledOverlapAddTest, ARatioOfTwoDoublesTheCrossingsAndKeepsTheLength)
    {
        const auto source = contour_moves_sine(20000, 64.0);

        const auto raised = D::resampled_overlap_add(source, std::vector<double>(source.size(), 2.0), 1024, 256);

        ASSERT_EQ(raised.size(), source.size());
        EXPECT_NEAR(crossing_rate(raised, 4000, 16000), 2.0 * crossing_rate(source, 4000, 16000), 0.05 * crossing_rate(source, 4000, 16000));
    }

    TEST(KinesisResampledOverlapAddTest, AHopTheWindowsCannotCoverGivesACopy)
    {
        const auto source = contour_moves_sine(3000, 41.0);
        const std::vector<double> ratios(source.size(), 2.0);

        EXPECT_EQ(D::resampled_overlap_add(source, ratios, 512, 300), source);
        EXPECT_EQ(D::resampled_overlap_add(source, ratios, 512, 0), source);
        EXPECT_TRUE(D::resampled_overlap_add({}, ratios, 512, 128).empty());
    }

}
}
