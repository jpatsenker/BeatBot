cmake_minimum_required(VERSION 3.22)
project(BeatBotWaveNetSynth VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)   # the trainer really wants optimised builds
endif()

option(BBWN_BUILD_PLUGIN "Build the JUCE VST3/AU plugin" ON)
option(BBWN_BUILD_TESTS  "Build the dependency-free ML core tests" OFF)

if(BBWN_BUILD_TESTS)
    add_executable(bbwn_tests tests/test_ml.cpp)
    enable_testing()
    add_test(NAME ml_core COMMAND bbwn_tests)
endif()

if(BBWN_BUILD_PLUGIN)
    include(FetchContent)
    FetchContent_Declare(JUCE
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG        8.0.6
        GIT_SHALLOW    TRUE)
    FetchContent_MakeAvailable(JUCE)

    juce_add_plugin(BeatBotWaveNet
        COMPANY_NAME "BeatBot"
        BUNDLE_ID com.beatbot.wavenetsynth
        PLUGIN_MANUFACTURER_CODE Btbt
        PLUGIN_CODE Bbwn
        FORMATS VST3 AU Standalone           # AU builds on macOS only
        IS_SYNTH TRUE
        NEEDS_MIDI_INPUT TRUE
        NEEDS_MIDI_OUTPUT FALSE
        COPY_PLUGIN_AFTER_BUILD TRUE         # installs into ~/Library/Audio/Plug-Ins
        PRODUCT_NAME "BeatBot WaveNet Synth")

    target_sources(BeatBotWaveNet PRIVATE
        src/plugin/PluginProcessor.cpp
        src/plugin/PluginEditor.cpp)

    target_compile_definitions(BeatBotWaveNet PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        JUCE_DISPLAY_SPLASH_SCREEN=0)

    if(APPLE)
        # Metal batch-parallel training backend (Objective-C++)
        target_sources(BeatBotWaveNet PRIVATE src/ml/MetalBackend.mm)
        set_source_files_properties(src/ml/MetalBackend.mm
            PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
        target_compile_definitions(BeatBotWaveNet PUBLIC BBWN_HAS_METAL=1)
        target_link_libraries(BeatBotWaveNet PRIVATE
            "-framework Metal" "-framework Foundation")
    endif()

    target_link_libraries(BeatBotWaveNet
        PRIVATE
            juce::juce_audio_utils
            juce::juce_dsp
        PUBLIC
            juce::juce_recommended_config_flags
            juce::juce_recommended_lto_flags
            juce::juce_recommended_warning_flags)
endif()
