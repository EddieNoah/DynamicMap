#include "VisualFeatureMap.h"
#include "VisualKeyframeIndex.h"

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <set>
#include <string>
#include <utility>

namespace {

cv::Mat Descriptor(unsigned char value) {
    cv::Mat descriptor(1, 32, CV_8U, cv::Scalar(0));
    for (int column = 0; column < descriptor.cols; ++column) {
        descriptor.at<unsigned char>(0, column) =
            static_cast<unsigned char>(value + column * 13u);
    }
    return descriptor.clone();
}

bool Check(bool condition, const std::string& message) {
    if (!condition) std::cerr << "FAIL: " << message << std::endl;
    return condition;
}

}  // namespace

int main() {
    bool ok = true;
    ORB_SLAM3::VisualFeatureVector features;
    for (int index = 0; index < 48; ++index) {
        ORB_SLAM3::VisualFeature feature;
        feature.position = Eigen::Vector3f(
            0.03f * static_cast<float>(index),
            0.02f * static_cast<float>(index % 7),
            2.0f + 0.01f * static_cast<float>(index));
        feature.descriptor = Descriptor(static_cast<unsigned char>(index));
        feature.observations = 4;
        features.push_back(std::move(feature));
    }
    ORB_SLAM3::VisualFeatureMap featureMap;
    std::string error;
    ok &= Check(featureMap.SetFeatures(std::move(features), &error),
                "feature map setup: " + error);

    ORB_SLAM3::VisualKeyframeRecord first;
    first.keyframe_id = 11;
    first.timestamp = 1.0;
    first.camera_center = Eigen::Vector3f(0.0f, 0.0f, 0.0f);
    first.descriptors = cv::Mat(24, 32, CV_8U);
    for (int row = 0; row < 24; ++row) {
        Descriptor(static_cast<unsigned char>(row)).copyTo(
            first.descriptors.row(row));
        first.feature_indices.push_back(static_cast<uint32_t>(row));
    }
    ORB_SLAM3::VisualKeyframeRecord second;
    second.keyframe_id = 12;
    second.timestamp = 2.0;
    second.camera_center = Eigen::Vector3f(1.0f, 0.0f, 0.0f);
    second.descriptors = cv::Mat(24, 32, CV_8U);
    for (int row = 0; row < 24; ++row) {
        const int featureIndex = 24 + row;
        Descriptor(static_cast<unsigned char>(featureIndex)).copyTo(
            second.descriptors.row(row));
        second.feature_indices.push_back(static_cast<uint32_t>(featureIndex));
    }
    ORB_SLAM3::VisualKeyframeRecordVector records;
    records.push_back(std::move(first));
    records.push_back(std::move(second));
    ORB_SLAM3::VisualKeyframeIndex index;
    ok &= Check(index.SetRecords(
                    std::move(records), featureMap.Size(), &error,
                    featureMap.PrefixFingerprint(featureMap.Size())),
                "index setup: " + error);

    ORB_SLAM3::VisualKeyframeIndexConfig config;
    config.top_keyframes = 1;
    config.top_k_per_query = 2;
    config.maximum_hamming_distance = 8;
    config.maximum_candidates = 32;
    config.minimum_candidates = 4;
    cv::Mat query(12, 32, CV_8U);
    for (int row = 0; row < query.rows; ++row) {
        Descriptor(static_cast<unsigned char>(row)).copyTo(query.row(row));
    }
    ORB_SLAM3::VisualKeyframeRetrievalResult retrieval;
    const std::vector<int> candidates = index.RetrieveCandidates(
        query, featureMap, config, &retrieval);
    ok &= Check(retrieval.attempted && retrieval.selected_keyframes == 1,
                "index selects one keyframe");
    ok &= Check(!candidates.empty() && candidates.front() == 0,
                "index returns the matching landmark proposal");
    ok &= Check(index.StoredDescriptorReferences() == 48 &&
                    index.UniqueDescriptorCount() == 48,
                "disjoint keyframes retain one runtime descriptor per landmark");

    // One persistent landmark can be referenced by several keyframes.  The
    // runtime matcher should store its descriptor once and propagate a match
    // to every containing keyframe, even with one nearest neighbour.
    ORB_SLAM3::VisualKeyframeRecord sharedFirst;
    sharedFirst.keyframe_id = 21;
    sharedFirst.timestamp = 3.0;
    sharedFirst.camera_center = Eigen::Vector3f::Zero();
    sharedFirst.descriptors = Descriptor(0);
    sharedFirst.feature_indices.push_back(0);
    ORB_SLAM3::VisualKeyframeRecord sharedSecond;
    sharedSecond.keyframe_id = 22;
    sharedSecond.timestamp = 4.0;
    sharedSecond.camera_center = Eigen::Vector3f::UnitX();
    sharedSecond.descriptors = cv::Mat(2, 32, CV_8U);
    Descriptor(0).copyTo(sharedSecond.descriptors.row(0));
    Descriptor(24).copyTo(sharedSecond.descriptors.row(1));
    sharedSecond.feature_indices.push_back(0);
    sharedSecond.feature_indices.push_back(24);
    ORB_SLAM3::VisualKeyframeRecordVector sharedRecords;
    sharedRecords.push_back(std::move(sharedFirst));
    sharedRecords.push_back(std::move(sharedSecond));
    ORB_SLAM3::VisualKeyframeIndex sharedIndex;
    ok &= Check(sharedIndex.SetRecords(
                    std::move(sharedRecords), featureMap.Size(), &error,
                    featureMap.PrefixFingerprint(featureMap.Size())),
                "shared-landmark index setup: " + error);
    ORB_SLAM3::VisualKeyframeIndexConfig sharedConfig = config;
    sharedConfig.top_keyframes = 2;
    sharedConfig.top_k_per_query = 1;
    sharedConfig.collect_candidate_sets = true;
    cv::Mat sharedQuery = Descriptor(0);
    ORB_SLAM3::VisualKeyframeRetrievalResult sharedRetrieval;
    const std::vector<int> sharedCandidates = sharedIndex.RetrieveCandidates(
        sharedQuery, featureMap, sharedConfig, &sharedRetrieval);
    ok &= Check(sharedIndex.StoredDescriptorReferences() == 3 &&
                    sharedIndex.UniqueDescriptorCount() == 2,
                "runtime index removes cross-keyframe descriptor duplicates");
    ok &= Check(sharedRetrieval.keyframes_with_votes == 2 &&
                    sharedRetrieval.selected_keyframes == 2,
                "a deduplicated landmark votes for every containing keyframe");
    ok &= Check(sharedCandidates.size() == 2 &&
                    sharedCandidates[0] == 0 && sharedCandidates[1] == 24,
                "selected shared keyframes expand to unique landmark candidates");
    bool candidateSetsPreserveRecordMembership =
        sharedRetrieval.candidate_sets.size() == 2;
    bool firstRecordHasOnlyItsMember = false;
    bool secondRecordHasBothMembers = false;
    for (const ORB_SLAM3::VisualKeyframeCandidateSet& candidateSet :
         sharedRetrieval.candidate_sets) {
        if (candidateSet.keyframe_id == 21) {
            firstRecordHasOnlyItsMember =
                candidateSet.feature_indices.size() == 1 &&
                candidateSet.feature_indices[0] == 0;
        } else if (candidateSet.keyframe_id == 22) {
            secondRecordHasBothMembers =
                candidateSet.feature_indices.size() == 2 &&
                candidateSet.feature_indices[0] == 0 &&
                candidateSet.feature_indices[1] == 24;
        }
    }
    ok &= Check(candidateSetsPreserveRecordMembership &&
                    firstRecordHasOnlyItsMember && secondRecordHasBothMembers,
                "per-keyframe proposals preserve record membership and shared landmarks");

    ORB_SLAM3::VisualKeyframeIndex quarantinedIndex;
    ok &= Check(quarantinedIndex.SetRecords(
                    sharedIndex.Records(), featureMap.Size(), &error,
                    featureMap.PrefixFingerprint(featureMap.Size()), 24),
                "retrieval quarantine has a trusted reference boundary");
    auto quarantinedConfig = sharedConfig;
    quarantinedConfig.exclude_unverified_appended_features = true;
    ORB_SLAM3::VisualKeyframeRetrievalResult quarantinedRetrieval;
    const auto quarantinedCandidates = quarantinedIndex.RetrieveCandidates(
        sharedQuery, featureMap, quarantinedConfig, &quarantinedRetrieval);
    ok &= Check(quarantinedCandidates == std::vector<int>{0} &&
                    std::all_of(quarantinedRetrieval.candidate_sets.begin(),
                        quarantinedRetrieval.candidate_sets.end(), [](const auto& proposal) {
                            return proposal.feature_indices == std::vector<int>{0};
                        }),
                "unverified suffix cannot consume candidate or per-keyframe proposal slots");
    const auto suffixQuery = Descriptor(24);
    ok &= Check(quarantinedIndex.RetrieveCandidates(suffixQuery, featureMap,
                    quarantinedConfig, &quarantinedRetrieval).empty() &&
                    quarantinedRetrieval.keyframes_with_votes == 0,
                "unverified suffix cannot vote for a retrieval record");
    auto verifiedFeatures = featureMap.Features();
    verifiedFeatures[24].globally_verified = true;
    ORB_SLAM3::VisualFeatureMap verifiedMap;
    ok &= Check(verifiedMap.SetFeatures(std::move(verifiedFeatures), &error),
                "independently verified suffix fixture");
    const auto verifiedCandidates = quarantinedIndex.RetrieveCandidates(
        suffixQuery, verifiedMap, quarantinedConfig, &quarantinedRetrieval);
    ok &= Check(std::find(verifiedCandidates.begin(), verifiedCandidates.end(), 24) !=
                    verifiedCandidates.end(),
                "verified appended geometry remains available to retrieval");

    // Distinct view-specific descriptors for one landmark must remain separate
    // retrieval signatures. The descriptor observed by the second record must
    // vote only for that record, rather than inheriting the first record's
    // canonical row through feature-only flattening.
    ORB_SLAM3::VisualFeatureVector bankFeatures = featureMap.Features();
    bankFeatures.front().descriptors.push_back(Descriptor(201));
    ORB_SLAM3::VisualFeatureMap bankMap;
    ok &= Check(bankMap.SetFeatures(std::move(bankFeatures), &error),
                "bank retrieval map setup: " + error);
    ORB_SLAM3::VisualKeyframeRecord bankFirst;
    bankFirst.keyframe_id = 31;
    bankFirst.timestamp = 5.0;
    bankFirst.camera_center = Eigen::Vector3f::Zero();
    bankFirst.descriptors = Descriptor(0);
    bankFirst.feature_indices.push_back(0);
    ORB_SLAM3::VisualKeyframeRecord bankSecond;
    bankSecond.keyframe_id = 32;
    bankSecond.timestamp = 6.0;
    bankSecond.camera_center = Eigen::Vector3f::UnitX();
    bankSecond.descriptors = Descriptor(201);
    bankSecond.feature_indices.push_back(0);
    ORB_SLAM3::VisualKeyframeRecordVector bankRecords;
    bankRecords.push_back(std::move(bankFirst));
    bankRecords.push_back(std::move(bankSecond));
    ORB_SLAM3::VisualKeyframeIndex bankIndex;
    ok &= Check(bankIndex.SetRecords(
                    std::move(bankRecords), bankMap.Size(), &error,
                    bankMap.PrefixFingerprint(bankMap.Size())),
                "bank retrieval index setup: " + error);
    ORB_SLAM3::VisualKeyframeIndexConfig bankConfig = config;
    bankConfig.top_keyframes = 2;
    bankConfig.collect_candidate_sets = true;
    cv::Mat alternateQuery = Descriptor(201);
    ORB_SLAM3::VisualKeyframeRetrievalResult alternateRetrieval;
    const std::vector<int> alternateCandidates = bankIndex.RetrieveCandidates(
        alternateQuery, bankMap, bankConfig, &alternateRetrieval);
    std::set<uint64_t> alternateRecords;
    for (const auto& candidate : alternateRetrieval.candidate_sets) {
        if (candidate.feature_indices.size() == 1 &&
            candidate.feature_indices.front() == 0) {
            alternateRecords.insert(candidate.keyframe_id);
        }
    }
    ok &= Check(alternateCandidates.size() == 1 && alternateCandidates.front() == 0 &&
                    alternateRecords == std::set<uint64_t>{31, 32} &&
                    bankIndex.UniqueDescriptorCount() == 2,
                "alternate appearance preserves cross-keyframe landmark support");
    cv::Mat canonicalQuery = Descriptor(0);
    ORB_SLAM3::VisualKeyframeRetrievalResult canonicalRetrieval;
    bankIndex.RetrieveCandidates(canonicalQuery, bankMap, bankConfig,
                                 &canonicalRetrieval);
    std::set<uint64_t> canonicalRecords;
    for (const auto& candidate : canonicalRetrieval.candidate_sets) {
        if (candidate.feature_indices.size() == 1 &&
            candidate.feature_indices.front() == 0) {
            canonicalRecords.insert(candidate.keyframe_id);
        }
    }
    ok &= Check(canonicalRecords == std::set<uint64_t>{31, 32},
                "canonical appearance keeps cross-keyframe landmark support");

    // A larger sidecar should use the runtime LSH index. Returned candidates
    // remain keyframe members and the query-descriptor metric counts each
    // query row once, independent of cross-keyframe landmark membership.
    ORB_SLAM3::VisualFeatureVector coarseFeatures;
    ORB_SLAM3::VisualKeyframeRecordVector coarseRecords;
    coarseFeatures.reserve(640);
    for (int recordIndex = 0; recordIndex < 10; ++recordIndex) {
        ORB_SLAM3::VisualKeyframeRecord record;
        record.keyframe_id = static_cast<uint64_t>(100 + recordIndex);
        record.timestamp = 10.0 + recordIndex;
        record.camera_center = Eigen::Vector3f(
            static_cast<float>(recordIndex), 0.0f, 0.0f);
        record.descriptors = cv::Mat(64, 32, CV_8U);
        for (int row = 0; row < 64; ++row) {
            const int featureIndex = recordIndex * 64 + row;
            ORB_SLAM3::VisualFeature feature;
            feature.position = Eigen::Vector3f(
                0.01f * featureIndex, 0.02f * (featureIndex % 17),
                2.0f + 0.001f * featureIndex);
            // Encode the feature index across all bytes to avoid the repeated
            // descriptors generated by an 8-bit scalar test helper.
            feature.descriptor = cv::Mat(1, 32, CV_8U);
            for (int column = 0; column < 32; ++column) {
                feature.descriptor.at<unsigned char>(0, column) =
                    static_cast<unsigned char>(
                        (featureIndex * 37 + column * 19 +
                         (featureIndex >> (column % 5))) & 0xff);
            }
            feature.observations = 3;
            feature.descriptor.copyTo(record.descriptors.row(row));
            record.feature_indices.push_back(
                static_cast<uint32_t>(featureIndex));
            coarseFeatures.push_back(std::move(feature));
        }
        coarseRecords.push_back(std::move(record));
    }
    ORB_SLAM3::VisualFeatureMap coarseMap;
    ok &= Check(coarseMap.SetFeatures(std::move(coarseFeatures), &error),
                "coarse feature map setup: " + error);
    ORB_SLAM3::VisualKeyframeIndex coarseIndex;
    ok &= Check(coarseIndex.SetRecords(
                    std::move(coarseRecords), coarseMap.Size(), &error,
                    coarseMap.PrefixFingerprint(coarseMap.Size())),
                "coarse keyframe index setup: " + error);
    cv::Mat coarseQuery(80, 32, CV_8U);
    for (int row = 0; row < coarseQuery.rows; ++row) {
        coarseMap.Features()[static_cast<std::size_t>(row)].descriptor.copyTo(
            coarseQuery.row(row));
    }
    ORB_SLAM3::VisualKeyframeIndexConfig coarseConfig;
    coarseConfig.top_keyframes = 3;
    coarseConfig.top_k_per_query = 4;
    coarseConfig.maximum_hamming_distance = 16;
    coarseConfig.maximum_candidates = 256;
    coarseConfig.coarse_max_candidates = 128;
    coarseConfig.coarse_max_query_descriptors = 40;
    ORB_SLAM3::VisualKeyframeRetrievalResult coarseRetrieval;
    const std::vector<int> coarseCandidates = coarseIndex.RetrieveCandidates(
        coarseQuery, coarseMap, coarseConfig, &coarseRetrieval);
    ok &= Check(coarseRetrieval.coarse_index_attempted &&
                    coarseRetrieval.coarse_index_used,
                "large sidecar uses the runtime LSH proposal");
    ok &= Check(coarseRetrieval.query_descriptors_considered == 40 &&
                    coarseRetrieval.voted_descriptors <= 40,
                "coarse retrieval bounds and de-duplicates query votes");
    ok &= Check(!coarseCandidates.empty() &&
                    coarseCandidates.size() <= 128 &&
                    coarseRetrieval.coarse_index_candidate_rows > 0,
                "coarse retrieval returns a bounded landmark proposal");

    ORB_SLAM3::VisualKeyframeIndexConfig flatConfig = coarseConfig;
    flatConfig.use_coarse_index = false;
    flatConfig.coarse_max_query_descriptors = 20;
    ORB_SLAM3::VisualKeyframeRetrievalResult flatRetrieval;
    const std::vector<int> flatCandidates = coarseIndex.RetrieveCandidates(
        coarseQuery, coarseMap, flatConfig, &flatRetrieval);
    ok &= Check(!flatRetrieval.coarse_index_attempted &&
                    !flatRetrieval.coarse_index_used &&
                    flatRetrieval.query_descriptors_considered == 20 &&
                    !flatCandidates.empty(),
                "coarse-index switch selects the flat fail-open path");

    // Append-only updates inherit the reference sidecar, whose feature
    // indices cover only the original prefix. Exact matches to the suffix
    // must still enter the bounded proposal before a full index rebuild.
    ORB_SLAM3::VisualFeatureVector updatedFeatures;
    updatedFeatures.reserve(coarseMap.Size() + 20);
    for (const ORB_SLAM3::VisualFeature& source : coarseMap.Features()) {
        ORB_SLAM3::VisualFeature copy = source;
        copy.descriptor = source.descriptor.clone();
        updatedFeatures.push_back(std::move(copy));
    }
    cv::Mat appendedQuery(20, 32, CV_8U);
    for (int row = 0; row < appendedQuery.rows; ++row) {
        ORB_SLAM3::VisualFeature feature;
        feature.position = Eigen::Vector3f(
            8.0f + 0.02f * row, 1.0f, 2.5f);
        feature.descriptor = cv::Mat(1, 32, CV_8U);
        for (int column = 0; column < 32; ++column) {
            feature.descriptor.at<unsigned char>(0, column) =
                static_cast<unsigned char>(
                    (row * 53 + column * 97 +
                     ((row + 17) << (column % 3))) & 0xff);
        }
        feature.descriptor.copyTo(appendedQuery.row(row));
        feature.observations = 3;
        updatedFeatures.push_back(std::move(feature));
    }
    ORB_SLAM3::VisualFeatureMap updatedMap;
    ok &= Check(updatedMap.SetFeatures(std::move(updatedFeatures), &error),
                "append-only feature map setup: " + error);
    ok &= Check(coarseIndex.CompatibleWithFeatureMap(updatedMap),
                "reference sidecar accepts an unchanged feature prefix");
    ORB_SLAM3::VisualKeyframeIndexConfig appendedConfig = coarseConfig;
    appendedConfig.maximum_hamming_distance = 1;
    appendedConfig.maximum_candidates = 128;
    appendedConfig.coarse_max_candidates = 128;
    appendedConfig.coarse_max_query_descriptors = 20;
    ORB_SLAM3::VisualKeyframeRetrievalResult appendedRetrieval;
    const std::vector<int> appendedCandidates =
        coarseIndex.RetrieveCandidates(
            appendedQuery, updatedMap, appendedConfig, &appendedRetrieval);
    bool suffixOnly = !appendedCandidates.empty();
    for (const int candidate : appendedCandidates) {
        suffixOnly = suffixOnly &&
            candidate >= static_cast<int>(coarseMap.Size());
    }
    ok &= Check(appendedRetrieval.appended_landmarks_considered == 20 &&
                    appendedRetrieval.appended_landmarks_voted == 20 &&
                    appendedRetrieval.appended_landmarks_selected == 20 &&
                    appendedCandidates.size() == 20 && suffixOnly,
                "append-only landmarks participate in sidecar proposals");

    // Advancing the indexed extent must not disable the direct suffix lane.
    // Route records can be sparse or capped, while provenance still requires
    // all post-reference landmarks to remain eligible for descriptor voting.
    ORB_SLAM3::VisualKeyframeRecord provenanceRecord;
    provenanceRecord.keyframe_id = 90;
    provenanceRecord.timestamp = 9.0;
    provenanceRecord.camera_center = Eigen::Vector3f::Zero();
    provenanceRecord.descriptors =
        coarseMap.Features().front().descriptor.clone();
    provenanceRecord.feature_indices.push_back(0);
    ORB_SLAM3::VisualKeyframeRecordVector provenanceRecords;
    provenanceRecords.push_back(std::move(provenanceRecord));
    ORB_SLAM3::VisualKeyframeIndex fullyIndexedProvenance;
    ok &= Check(fullyIndexedProvenance.SetRecords(
                    std::move(provenanceRecords), updatedMap.Size(), &error,
                    updatedMap.PrefixFingerprint(updatedMap.Size()),
                    coarseMap.Size()),
                "fully indexed provenance setup: " + error);
    ORB_SLAM3::VisualKeyframeRetrievalResult provenanceRetrieval;
    const std::vector<int> provenanceCandidates =
        fullyIndexedProvenance.RetrieveCandidates(
            appendedQuery, updatedMap, appendedConfig,
            &provenanceRetrieval);
    bool provenanceSuffixOnly = provenanceCandidates.size() == 20;
    for (const int candidate : provenanceCandidates) {
        provenanceSuffixOnly = provenanceSuffixOnly &&
            candidate >= static_cast<int>(coarseMap.Size());
    }
    ok &= Check(provenanceRetrieval.appended_landmarks_considered == 20 &&
                    provenanceRetrieval.appended_landmarks_voted == 20 &&
                    provenanceRetrieval.appended_landmarks_selected == 20 &&
                    provenanceSuffixOnly,
                "indexed suffix retains its direct provenance proposal");

    // A registered query update should turn its actual per-frame descriptors
    // into persistent place records. The extension de-duplicates repeated
    // observations of one landmark in a frame, samples bounded context, keeps
    // all suffix landmarks represented, and advances the fingerprint to the
    // complete updated map.
    ORB_SLAM3::VisualFeatureVector routeFeatures;
    routeFeatures.reserve(featureMap.Size() + 2);
    for (const ORB_SLAM3::VisualFeature& source : featureMap.Features()) {
        ORB_SLAM3::VisualFeature copy = source;
        copy.descriptor = source.descriptor.clone();
        routeFeatures.push_back(std::move(copy));
    }
    for (int suffix = 0; suffix < 2; ++suffix) {
        ORB_SLAM3::VisualFeature feature;
        feature.position = Eigen::Vector3f(
            3.0f + 0.2f * suffix, 0.5f, 2.5f);
        feature.descriptor = Descriptor(
            static_cast<unsigned char>(200 + suffix * 20));
        feature.observations = 3;
        routeFeatures.push_back(std::move(feature));
    }
    ORB_SLAM3::VisualFeatureMap routeUpdatedMap;
    ok &= Check(routeUpdatedMap.SetFeatures(std::move(routeFeatures), &error),
                "route-updated feature map setup: " + error);

    ORB_SLAM3::VisualFeatureObservationVector routeObservations;
    ORB_SLAM3::VisualFeatureObservationAssociationVector routeAssociations;
    const auto AddRouteObservation = [&](int frameIndex,
                                         std::size_t featureIndex,
                                         const cv::Mat& descriptor) {
        ORB_SLAM3::VisualFeatureObservation observation;
        observation.position =
            routeUpdatedMap.Features()[featureIndex].position;
        observation.camera_center = Eigen::Vector3f(
            0.1f * static_cast<float>(frameIndex - 100), 0.0f, 0.0f);
        observation.has_camera_center = true;
        observation.descriptor = descriptor.clone();
        observation.frame_index = frameIndex;
        observation.timestamp = 0.05 * static_cast<double>(frameIndex);
        observation.source_id = 7;
        routeObservations.push_back(std::move(observation));
        routeAssociations.push_back(featureIndex);
    };
    for (int frame = 100; frame < 103; ++frame) {
        // The exact second observation of feature 48 must replace this first,
        // less representative duplicate inside the same frame.
        AddRouteObservation(frame, 48, Descriptor(201));
        AddRouteObservation(frame, 48, Descriptor(200));
        AddRouteObservation(frame, 49, Descriptor(220));
        AddRouteObservation(frame, static_cast<std::size_t>(frame - 100),
                            Descriptor(static_cast<unsigned char>(frame - 100)));
        AddRouteObservation(frame,
                            static_cast<std::size_t>(frame - 100 + 3),
                            Descriptor(static_cast<unsigned char>(frame - 97)));
    }

    ORB_SLAM3::VisualKeyframeIndexConfig extensionConfig = config;
    extensionConfig.maximum_keyframes = index.Size() + 2;
    extensionConfig.maximum_descriptors_per_keyframe = 3;
    extensionConfig.minimum_descriptors_per_keyframe = 2;
    ORB_SLAM3::VisualKeyframeIndex extendedIndex;
    ORB_SLAM3::VisualKeyframeIndexExtensionReport extensionReport;
    ok &= Check(index.ExtendWithObservations(
                    routeUpdatedMap, featureMap.Size(), routeObservations,
                    routeAssociations, extensionConfig, &extendedIndex,
                    &extensionReport, &error),
                "query observations extend keyframe index: " + error);
    ok &= Check(extensionReport.full_suffix_indexed &&
                    extensionReport.duplicate_frame_landmarks == 3 &&
                    extensionReport.candidate_frames == 3 &&
                    extensionReport.capacity_dropped_frames == 1 &&
                    extensionReport.records_added == 2 &&
                    extensionReport.descriptor_references_added == 6 &&
                    extensionReport.appended_features_covered == 2 &&
                    extendedIndex.Size() == index.Size() + 2 &&
                    extendedIndex.IndexedFeatureCount() ==
                        routeUpdatedMap.Size() &&
                    extendedIndex.ReferenceFeatureCount() ==
                        featureMap.Size() &&
                    extendedIndex.CompatibleWithFeatureMap(routeUpdatedMap),
                "bounded extension covers and fingerprints the full suffix");
    bool exactMeasuredDescriptor = false;
    for (std::size_t recordIndex = index.Size();
         recordIndex < extendedIndex.Records().size(); ++recordIndex) {
        const ORB_SLAM3::VisualKeyframeRecord& record =
            extendedIndex.Records()[recordIndex];
        for (std::size_t row = 0; row < record.feature_indices.size(); ++row) {
            if (record.feature_indices[row] == 48) {
                exactMeasuredDescriptor = cv::norm(
                    record.descriptors.row(static_cast<int>(row)),
                    Descriptor(200), cv::NORM_HAMMING) == 0.0;
            }
        }
    }
    ok &= Check(exactMeasuredDescriptor,
                "same-frame de-duplication keeps the closest measured descriptor");

    ORB_SLAM3::VisualKeyframeIndexConfig routeRetrievalConfig = config;
    routeRetrievalConfig.top_keyframes = 2;
    routeRetrievalConfig.maximum_hamming_distance = 1;
    routeRetrievalConfig.minimum_candidates = 1;
    cv::Mat routeQuery(2, 32, CV_8U);
    Descriptor(200).copyTo(routeQuery.row(0));
    Descriptor(220).copyTo(routeQuery.row(1));
    ORB_SLAM3::VisualKeyframeRetrievalResult routeRetrieval;
    const std::vector<int> routeCandidates =
        extendedIndex.RetrieveCandidates(
            routeQuery, routeUpdatedMap, routeRetrievalConfig,
            &routeRetrieval);
    ok &= Check(std::find(routeCandidates.begin(), routeCandidates.end(), 48) !=
                        routeCandidates.end() &&
                    std::find(routeCandidates.begin(), routeCandidates.end(), 49) !=
                        routeCandidates.end() &&
                    routeRetrieval.appended_landmarks_considered == 2 &&
                    routeRetrieval.appended_landmarks_voted == 2 &&
                    routeRetrieval.appended_landmarks_selected == 2 &&
                    routeRetrieval.route_records_considered == 2 &&
                    routeRetrieval.route_records_with_votes == 2 &&
                    routeRetrieval.route_records_selected == 2 &&
                    routeRetrieval.appended_landmarks_keyframe_proposed == 2 &&
                    routeRetrieval.appended_landmarks_direct_proposed == 2,
                "query place records retrieve suffix landmarks as indexed members");

    cv::Mat mixedRouteQuery(14, 32, CV_8U);
    for (int row = 0; row < 12; ++row) {
        Descriptor(static_cast<unsigned char>(row)).copyTo(
            mixedRouteQuery.row(row));
    }
    Descriptor(200).copyTo(mixedRouteQuery.row(12));
    Descriptor(220).copyTo(mixedRouteQuery.row(13));
    ORB_SLAM3::VisualKeyframeIndexConfig routeSupplementConfig =
        routeRetrievalConfig;
    routeSupplementConfig.top_keyframes = 1;
    ORB_SLAM3::VisualKeyframeRetrievalResult routeSupplementDisabled;
    extendedIndex.RetrieveCandidates(
        mixedRouteQuery, routeUpdatedMap, routeSupplementConfig,
        &routeSupplementDisabled);
    ok &= Check(routeSupplementDisabled.selected_keyframes == 1 &&
                    routeSupplementDisabled.route_records_selected == 0,
                "route supplement remains disabled by default");
    routeSupplementConfig.supplement_route_records = true;
    ORB_SLAM3::VisualKeyframeRetrievalResult routeSupplementRetrieval;
    extendedIndex.RetrieveCandidates(
        mixedRouteQuery, routeUpdatedMap, routeSupplementConfig,
        &routeSupplementRetrieval);
    ok &= Check(routeSupplementRetrieval.selected_keyframes == 2 &&
                    routeSupplementRetrieval.route_records_selected == 1 &&
                    routeSupplementRetrieval
                            .appended_landmarks_keyframe_proposed > 0,
                "route record supplements a stronger legacy top keyframe");

    ORB_SLAM3::VisualKeyframeIndexConfig noCapacityConfig = extensionConfig;
    noCapacityConfig.maximum_keyframes = index.Size();
    ORB_SLAM3::VisualKeyframeIndex noCapacityIndex;
    ORB_SLAM3::VisualKeyframeIndexExtensionReport noCapacityReport;
    ok &= Check(!index.ExtendWithObservations(
                    routeUpdatedMap, featureMap.Size(), routeObservations,
                    routeAssociations, noCapacityConfig, &noCapacityIndex,
                    &noCapacityReport, &error) &&
                    noCapacityReport.capacity_dropped_frames == 3,
                "insufficient record capacity fails closed before rebinding suffix");
    noCapacityConfig.allow_query_capacity_growth = true;
    noCapacityConfig.maximum_query_keyframes = index.Size()+20;
    ok &= Check(index.ExtendWithObservations(routeUpdatedMap,featureMap.Size(),routeObservations,
        routeAssociations,noCapacityConfig,&noCapacityIndex,&noCapacityReport,&error) &&
        noCapacityReport.full_suffix_indexed && noCapacityIndex.Size() > index.Size(),
        "persistent query capacity grows past the initial-map budget with full suffix coverage");
    noCapacityConfig.allow_query_capacity_growth = false;

    const std::string path = "/tmp/visual_keyframe_index_test.kidx";
    ORB_SLAM3::VisualFeatureObservationVector appearanceObservations;
    ORB_SLAM3::VisualFeatureObservationAssociationVector appearanceAssociations;
    for (int frame = 200; frame < 203; ++frame) {
        for (std::size_t featureIndex = 0; featureIndex < 3; ++featureIndex) {
            ORB_SLAM3::VisualFeatureObservation observation;
            observation.position = featureMap.Features()[featureIndex].position;
            observation.camera_center = Eigen::Vector3f(0.1f * (frame - 200), 0, 0);
            observation.has_camera_center = true;
            observation.descriptor = Descriptor(static_cast<unsigned char>(featureIndex));
            observation.frame_index = frame;
            observation.timestamp = frame * 0.05;
            observation.source_id = 9;
            appearanceObservations.push_back(observation);
            appearanceAssociations.push_back(featureIndex);
        }
    }
    ORB_SLAM3::VisualKeyframeIndex appearanceIndex, inheritedIndex;
    ORB_SLAM3::VisualKeyframeIndexExtensionReport appearanceReport;
    ok &= Check(index.ExtendWithObservations(featureMap, featureMap.Size(),
                    appearanceObservations, appearanceAssociations, extensionConfig,
                    &inheritedIndex, &appearanceReport, &error) &&
                    inheritedIndex.Size() == index.Size(),
                "default extension preserves existing-only route behavior");
    ok &= Check(index.ExtendWithObservations(featureMap, featureMap.Size(),
                    appearanceObservations, appearanceAssociations, extensionConfig,
                    &appearanceIndex, &appearanceReport, &error, true) &&
                    appearanceReport.records_added == 2 &&
                    appearanceReport.appended_features == 0 &&
                    appearanceReport.appended_features_covered == 0 &&
                    appearanceIndex.Size() == index.Size() + 2 &&
                    appearanceIndex.ReferenceFeatureCount() == index.ReferenceFeatureCount() &&
                    appearanceIndex.CompatibleWithFeatureMap(featureMap),
                "verified existing-only appearance views create bounded route records");

    ORB_SLAM3::VisualFeatureVector bankUpdatedFeatures(featureMap.Features());
    bankUpdatedFeatures[0].descriptors.push_back(Descriptor(201));
    ORB_SLAM3::VisualFeatureMap bankUpdatedMap;
    ok &= Check(bankUpdatedMap.SetFeatures(std::move(bankUpdatedFeatures), &error) &&
                    bankUpdatedMap.PrefixFingerprint(bankUpdatedMap.Size()) ==
                        featureMap.PrefixFingerprint(featureMap.Size()),
                "bank-only generation preserves the inherited index fingerprint");
    const auto PreservesInheritedIndex = [&](const ORB_SLAM3::VisualKeyframeIndex& candidate) {
        if (candidate.Size() != index.Size() ||
            candidate.IndexedFeatureCount() != index.IndexedFeatureCount() ||
            candidate.ReferenceFeatureCount() != index.ReferenceFeatureCount() ||
            candidate.FeatureFingerprint() != index.FeatureFingerprint() ||
            !candidate.CompatibleWithFeatureMap(bankUpdatedMap)) return false;
        for (std::size_t row = 0; row < index.Size(); ++row) {
            const auto& original = index.Records()[row];
            const auto& retained = candidate.Records()[row];
            if (retained.keyframe_id != original.keyframe_id ||
                retained.timestamp != original.timestamp ||
                (retained.camera_center - original.camera_center).norm() != 0.0f ||
                retained.feature_indices != original.feature_indices ||
                retained.descriptors.size() != original.descriptors.size() ||
                cv::norm(retained.descriptors, original.descriptors, cv::NORM_HAMMING) != 0.0)
                return false;
        }
        return true;
    };
    for (int mode = 0; mode < 2; ++mode) {
        const bool explicitAppearance = mode != 0;
        ORB_SLAM3::VisualKeyframeIndex sparseIndex, fullCapacityAppearanceIndex;
        ORB_SLAM3::VisualKeyframeIndexExtensionReport sparseReport, fullCapacityReport;
        ORB_SLAM3::VisualKeyframeIndexConfig sparseConfig = extensionConfig;
        sparseConfig.maximum_descriptors_per_keyframe = 8;
        sparseConfig.minimum_descriptors_per_keyframe = 4;
        error = "stale error";
        const bool sparseSucceeded = explicitAppearance
            ? index.ExtendWithObservations(bankUpdatedMap, featureMap.Size(),
                  appearanceObservations, appearanceAssociations, sparseConfig,
                  &sparseIndex, &sparseReport, &error, true)
            : index.ExtendWithObservations(bankUpdatedMap, featureMap.Size(),
                  appearanceObservations, appearanceAssociations, sparseConfig,
                  &sparseIndex, &sparseReport, &error);
        ok &= Check(sparseSucceeded && error.empty() &&
                        PreservesInheritedIndex(sparseIndex) &&
                        sparseReport.input_observations == appearanceObservations.size() &&
                        sparseReport.associated_observations == appearanceObservations.size() &&
                        sparseReport.insufficient_descriptor_frames == (explicitAppearance ? 3 : 0) &&
                        sparseReport.candidate_records == 0 &&
                        sparseReport.records_added == 0 &&
                        sparseReport.descriptor_references_added == 0 &&
                        sparseReport.appended_features == 0 &&
                        sparseReport.appended_features_covered == 0 &&
                        sparseReport.full_suffix_indexed,
                    explicitAppearance
                        ? "sparse verified appearance learning retains the compatible sidecar"
                        : "default sparse existing-only extension retains the compatible sidecar");
        error = "stale error";
        const bool fullCapacitySucceeded = explicitAppearance
            ? index.ExtendWithObservations(bankUpdatedMap, featureMap.Size(),
                  appearanceObservations, appearanceAssociations, noCapacityConfig,
                  &fullCapacityAppearanceIndex, &fullCapacityReport, &error, true)
            : index.ExtendWithObservations(bankUpdatedMap, featureMap.Size(),
                  appearanceObservations, appearanceAssociations, noCapacityConfig,
                  &fullCapacityAppearanceIndex, &fullCapacityReport, &error);
        ok &= Check(fullCapacitySucceeded && error.empty() &&
                        PreservesInheritedIndex(fullCapacityAppearanceIndex) &&
                        fullCapacityReport.capacity_dropped_frames == (explicitAppearance ? 3 : 0) &&
                        fullCapacityReport.capacity_dropped_records == (explicitAppearance ? 3 : 0) &&
                        fullCapacityReport.records_added == 0 &&
                        fullCapacityReport.descriptor_references_added == 0 &&
                        fullCapacityReport.appended_features == 0 &&
                        fullCapacityReport.appended_features_covered == 0 &&
                        fullCapacityReport.full_suffix_indexed,
                    explicitAppearance
                        ? "full record capacity preserves verified bank-only learning and reports dropped records"
                        : "default full-capacity existing-only extension retains the compatible sidecar");
    }
    ORB_SLAM3::VisualKeyframeIndex uncoveredAppearanceSuffixIndex;
    ORB_SLAM3::VisualKeyframeIndexExtensionReport uncoveredAppearanceSuffixReport;
    ok &= Check(!index.ExtendWithObservations(routeUpdatedMap, featureMap.Size(),
                    routeObservations, routeAssociations, noCapacityConfig,
                    &uncoveredAppearanceSuffixIndex, &uncoveredAppearanceSuffixReport,
                    &error, true) &&
                    uncoveredAppearanceSuffixReport.appended_features == 2 &&
                    !uncoveredAppearanceSuffixReport.full_suffix_indexed,
                "appearance record option cannot bypass new-landmark coverage at full capacity");
    ok &= Check(!index.ExtendWithObservations(routeUpdatedMap, featureMap.Size(),
                    appearanceObservations, appearanceAssociations, extensionConfig,
                    &uncoveredAppearanceSuffixIndex, &uncoveredAppearanceSuffixReport,
                    &error, true) &&
                    uncoveredAppearanceSuffixReport.appended_features == 2 &&
                    uncoveredAppearanceSuffixReport.appended_features_covered == 0 &&
                    !uncoveredAppearanceSuffixReport.full_suffix_indexed,
                "appearance-only observations cannot cover a new-landmark suffix");
    // Whole-scan occupancy must survive a retrieval-record budget limit.
    // A valid inherited index can bind the map namespace while verified
    // suffix descriptors remain searchable without per-point KF records.
    auto fallbackFeatures = routeUpdatedMap.Features();
    for (std::size_t i = featureMap.Size(); i < fallbackFeatures.size(); ++i)
        fallbackFeatures[i].globally_verified = true;
    ORB_SLAM3::VisualFeatureMap fallbackMap;
    ORB_SLAM3::VisualKeyframeIndex fallbackIndex;
    ok &= Check(fallbackMap.SetFeatures(std::move(fallbackFeatures), &error) &&
                    fallbackIndex.SetRecords(index.Records(), fallbackMap.Size(), &error,
                        fallbackMap.PrefixFingerprint(fallbackMap.Size()),
                        index.ReferenceFeatureCount()) &&
                    fallbackIndex.CompatibleWithFeatureMap(fallbackMap),
                "inherited records remain valid with a probability-committed suffix");
    auto fallbackConfig = extensionConfig;
    fallbackConfig.exclude_unverified_appended_features = true;
    fallbackConfig.minimum_candidates = 1;
    fallbackConfig.maximum_hamming_distance = 0;
    for (std::size_t i = featureMap.Size(); i < fallbackMap.Size(); ++i) {
        const auto proposed = fallbackIndex.RetrieveCandidates(
            fallbackMap.Features()[i].descriptor, fallbackMap, fallbackConfig);
        ok &= Check(std::find(proposed.begin(), proposed.end(), static_cast<int>(i)) !=
                        proposed.end(),
                    "committed suffix stays searchable without new keyframe records");
    }
    ok &= Check(index.SaveAtomic(path, &error), "index save: " + error);
    ORB_SLAM3::VisualKeyframeIndex loaded;
    ok &= Check(ORB_SLAM3::VisualKeyframeIndex::Load(
                    path, &loaded, &error),
                "index load: " + error);
    ok &= Check(loaded.Size() == 2 &&
                    loaded.CompatibleWithFeatureCount(featureMap.Size()) &&
                    loaded.CompatibleWithFeatureMap(featureMap),
                "index save/load preserves records and compatibility");
    ok &= Check(loaded.TransformPositions(
                    2.0f, Eigen::Matrix3f::Identity(),
                    Eigen::Vector3f(1.0f, 2.0f, 3.0f), &error),
                "index pose transform: " + error);
    ok &= Check((loaded.Records()[0].camera_center -
                 Eigen::Vector3f(1.0f, 2.0f, 3.0f)).norm() < 1e-6f,
                "index transforms keyframe camera centers");

    // Version-4 sidecars retain the actual multi-view observation graph while
    // records without geometry remain valid legacy-compatible records.
    ORB_SLAM3::VisualKeyframeRecord graphRecord;
    graphRecord.keyframe_id = 901;
    graphRecord.timestamp = 9.0;
    graphRecord.camera_center = Eigen::Vector3f(0.3f, 0.4f, 0.5f);
    graphRecord.camera_from_world = Eigen::Matrix4f::Identity();
    graphRecord.camera_from_world(0, 3) = -0.3f;
    graphRecord.camera_from_world(1, 3) = -0.4f;
    graphRecord.camera_from_world(2, 3) = -0.5f;
    graphRecord.descriptors = cv::Mat(2, 32, CV_8U);
    graphRecord.feature_indices = {0, 1};
    graphRecord.pixels = {Eigen::Vector2f(10.0f, 20.0f),
                          Eigen::Vector2f(30.0f, 40.0f)};
    graphRecord.octaves = {0, 2};
    graphRecord.inverse_sigma2 = {1.0f, 0.25f};
    Descriptor(7).copyTo(graphRecord.descriptors.row(0));
    Descriptor(8).copyTo(graphRecord.descriptors.row(1));
    ORB_SLAM3::VisualKeyframeIndex graphIndex;
    ORB_SLAM3::VisualKeyframeRecordVector graphRecords;
    graphRecords.push_back(std::move(graphRecord));
    ok &= Check(graphIndex.SetRecords(std::move(graphRecords), featureMap.Size(),
                                      &error,
                                      featureMap.PrefixFingerprint(featureMap.Size())) &&
                    graphIndex.HasCompleteObservationGraph(),
                "complete multi-view observation graph setup");
    const std::string graphPath = "/tmp/visual_keyframe_index_graph_test.kidx";
    ok &= Check(graphIndex.SaveAtomic(graphPath, &error),
                "multi-view graph sidecar save: " + error);
    ORB_SLAM3::VisualKeyframeIndex loadedGraph;
    ok &= Check(ORB_SLAM3::VisualKeyframeIndex::Load(graphPath, &loadedGraph,
                                                     &error) &&
                    loadedGraph.HasCompleteObservationGraph() &&
                    loadedGraph.Records().front().pixels.size() == 2 &&
                    loadedGraph.Records().front().octaves[1] == 2 &&
                    std::abs(loadedGraph.Records().front().pixels[1].x() - 30.0f) < 1e-6f,
                "multi-view observation graph survives versioned save/load");

    const std::string extendedPath =
        "/tmp/visual_keyframe_index_extended_test.kidx";
    ok &= Check(extendedIndex.SaveAtomic(extendedPath, &error),
                "extended index save: " + error);
    ORB_SLAM3::VisualKeyframeIndex reloadedExtended;
    ok &= Check(ORB_SLAM3::VisualKeyframeIndex::Load(
                    extendedPath, &reloadedExtended, &error) &&
                    reloadedExtended.Size() == extendedIndex.Size() &&
                    reloadedExtended.IndexedFeatureCount() ==
                        routeUpdatedMap.Size() &&
                    reloadedExtended.ReferenceFeatureCount() ==
                        featureMap.Size() &&
                    reloadedExtended.CompatibleWithFeatureMap(routeUpdatedMap),
                "extended sidecar survives save/load with full fingerprint");

    ORB_SLAM3::VisualFeatureVector alteredFeatures;
    for (const ORB_SLAM3::VisualFeature& source : featureMap.Features()) {
        ORB_SLAM3::VisualFeature copy = source;
        copy.descriptor = source.descriptor.clone();
        alteredFeatures.push_back(std::move(copy));
    }
    alteredFeatures[0].position.x() += 0.25f;
    ORB_SLAM3::VisualFeatureMap alteredMap;
    ok &= Check(alteredMap.SetFeatures(std::move(alteredFeatures), &error),
                "altered feature map setup: " + error);
    ok &= Check(!loaded.CompatibleWithFeatureMap(alteredMap),
                "fingerprint rejects a reordered or modified feature prefix");
    ok &= Check(!loaded.RefreshFeatureFingerprint(alteredMap, &error),
                "fingerprint refresh refuses an unverified changed prefix");
    ok &= Check(loaded.RefreshFeatureFingerprint(alteredMap, &error, false) &&
                    loaded.CompatibleWithFeatureMap(alteredMap),
                "explicit override can rebind an intentionally changed prefix");
    std::remove(path.c_str());
    std::remove(extendedPath.c_str());
    std::remove(graphPath.c_str());
    return ok ? 0 : 1;
}
