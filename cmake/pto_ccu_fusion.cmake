# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# --------------------------------------------------------------------------------
# Automatic CCU fusion preprocessing, controlled by PTO_AUTO_CCU (directory variable
# or target property). Include this module and set(PTO_AUTO_CCU ON) before or after
# defining CCE device targets; any device target containing a __ccu__ definition is
# automatically lowered before compilation.

if(CMAKE_VERSION VERSION_LESS 3.19)
    # Do not break non-CCU users on CMake 3.16~3.18; only error if PTO_AUTO_CCU is enabled.
    if(NOT COMMAND _pto_auto_ccu_version_guard)
        function(_pto_auto_ccu_version_guard var access value)
            if(access STREQUAL "MODIFIED_ACCESS" AND value)
                message(FATAL_ERROR "PTO_AUTO_CCU requires CMake 3.19 or later (found ${CMAKE_VERSION})")
            endif()
        endfunction()
        variable_watch(PTO_AUTO_CCU _pto_auto_ccu_version_guard)
    endif()
    if(PTO_AUTO_CCU)
        message(FATAL_ERROR "PTO_AUTO_CCU requires CMake 3.19 or later (found ${CMAKE_VERSION})")
    endif()
    return()
endif()

if(NOT COMMAND _pto_auto_ccu_finalize)
    if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/extract_ccu_fusion.py")
        set(_pto_ccu_extractor "${CMAKE_CURRENT_LIST_DIR}/extract_ccu_fusion.py")
    else()
        set(_pto_ccu_extractor "${CMAKE_CURRENT_LIST_DIR}/../tools/ccu/extract_ccu_fusion.py")
    endif()
    set_property(GLOBAL PROPERTY _PTO_CCU_FUSION_EXTRACTOR "${_pto_ccu_extractor}")
    unset(_pto_ccu_extractor)

    # Generate the host registration header and the lowered AIV source for a CCU entry.
    function(_pto_generate_ccu_fusion)
        cmake_parse_arguments(PARSE_ARGV 0 CCU ""
            "ARCH;SOURCE;AIV_SOURCE;SOURCE_DIR;BINARY_DIR;OUTPUT_HEADER;OUTPUT_AIV;OUTPUT_CCU"
            "PREPROCESS_OPTIONS;DEPENDS")
        if(CCU_UNPARSED_ARGUMENTS OR CCU_KEYWORDS_MISSING_VALUES)
            message(FATAL_ERROR "Invalid arguments to _pto_generate_ccu_fusion")
        endif()
        foreach(arg ARCH SOURCE AIV_SOURCE SOURCE_DIR BINARY_DIR OUTPUT_HEADER OUTPUT_AIV)
            if(NOT DEFINED CCU_${arg} OR "${CCU_${arg}}" STREQUAL "")
                message(FATAL_ERROR "_pto_generate_ccu_fusion requires ${arg}")
            endif()
        endforeach()

        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        get_property(extractor GLOBAL PROPERTY _PTO_CCU_FUSION_EXTRACTOR)
        foreach(arg SOURCE AIV_SOURCE)
            get_filename_component(CCU_${arg} "${CCU_${arg}}" ABSOLUTE BASE_DIR "${CCU_SOURCE_DIR}")
        endforeach()
        foreach(arg OUTPUT_HEADER OUTPUT_AIV)
            get_filename_component(CCU_${arg} "${CCU_${arg}}" ABSOLUTE BASE_DIR "${CCU_BINARY_DIR}")
        endforeach()

        set(args_file "${CCU_OUTPUT_HEADER}.args")
        set(preprocess_args "-xcce\n--cce-aicore-arch=${CCU_ARCH}\n")
        foreach(option IN LISTS CCU_PREPROCESS_OPTIONS)
            string(APPEND preprocess_args "${option}\n")
        endforeach()
        file(GENERATE OUTPUT "${args_file}" CONTENT "${preprocess_args}")

        set(depfile "${CCU_OUTPUT_HEADER}.d")
        file(RELATIVE_PATH depfile_target "${CMAKE_BINARY_DIR}" "${CCU_OUTPUT_HEADER}")
        set(depfile_args)
        if(CMAKE_GENERATOR MATCHES "Ninja" OR NOT CMAKE_VERSION VERSION_LESS 3.20)
            set(depfile_args DEPFILE "${depfile}")
        endif()

        get_filename_component(aiv_dir "${CCU_OUTPUT_AIV}" DIRECTORY)
        set(ccu_output_args)
        if(CCU_OUTPUT_CCU)
            set(ccu_output_args --ccu-output "${CCU_OUTPUT_CCU}")
        endif()

        add_custom_command(
            OUTPUT "${CCU_OUTPUT_HEADER}" "${CCU_OUTPUT_AIV}" ${CCU_OUTPUT_CCU}
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${aiv_dir}"
            COMMAND "${Python3_EXECUTABLE}" "${extractor}"
                --compiler "${CMAKE_CXX_COMPILER}" --args-file "${args_file}"
                --explicit-ccu --source "${CCU_SOURCE}" --aiv-source "${CCU_AIV_SOURCE}"
                --output "${CCU_OUTPUT_HEADER}" --aiv-output "${CCU_OUTPUT_AIV}"
                ${ccu_output_args}
                --depfile "${depfile}" --depfile-target "${depfile_target}"
            DEPENDS "${extractor}" "${args_file}" "${CCU_SOURCE}" "${CCU_AIV_SOURCE}" ${CCU_DEPENDS}
            ${depfile_args}
            VERBATIM)
    endfunction()

    function(_pto_find_ccu_sources result single_result base_dir)
        set(ccu_sources)
        set(single_sources)
        set(candidates)
        set(target_sources)
        foreach(source IN LISTS ARGN)
            if(source MATCHES "[.](cpp|cc|cxx)$")
                get_filename_component(path "${source}" ABSOLUTE BASE_DIR "${base_dir}")
                get_source_file_property(generated "${source}" DIRECTORY "${base_dir}" GENERATED)
                if(EXISTS "${path}" AND NOT generated)
                    list(APPEND target_sources "${source}")
                    # Re-run configuration when a regular source adds or removes a CCU definition.
                    set_property(DIRECTORY "${base_dir}" APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
                    file(STRINGS "${path}" marker REGEX "__ccu__" LIMIT_COUNT 1)
                    if(marker)
                        list(APPEND candidates "${source}")
                    endif()
                endif()
            endif()
        endforeach()

        if(candidates)
            find_package(Python3 REQUIRED COMPONENTS Interpreter)
            get_property(extractor GLOBAL PROPERTY _PTO_CCU_FUSION_EXTRACTOR)
            set_property(DIRECTORY "${base_dir}" APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${extractor}")
            execute_process(
                COMMAND "${Python3_EXECUTABLE}" "${extractor}" --classify-ccu-sources ${candidates}
                    --target-sources ${target_sources}
                WORKING_DIRECTORY "${base_dir}"
                RESULT_VARIABLE status
                OUTPUT_VARIABLE classified_sources
                OUTPUT_STRIP_TRAILING_WHITESPACE)
            if(NOT status STREQUAL "0")
                message(FATAL_ERROR "Failed to inspect CCU sources in ${base_dir}")
            endif()
            string(REPLACE "\n" ";" classified_sources "${classified_sources}")
            foreach(entry IN LISTS classified_sources)
                if(entry MATCHES "^SINGLE:(.+)$")
                    list(APPEND ccu_sources "${CMAKE_MATCH_1}")
                    list(APPEND single_sources "${CMAKE_MATCH_1}")
                elseif(entry MATCHES "^SPLIT:(.+)$")
                    list(APPEND ccu_sources "${CMAKE_MATCH_1}")
                endif()
            endforeach()
        endif()
        set(${result} "${ccu_sources}" PARENT_SCOPE)
        set(${single_result} "${single_sources}" PARENT_SCOPE)
    endfunction()

    function(_pto_extract_cce_arch target dir out_arch)
        set(found "")
        set(all_opts)
        get_directory_property(cxx_flags DIRECTORY "${dir}" DEFINITION CMAKE_CXX_FLAGS)
        if(cxx_flags)
            separate_arguments(cxx_flags_list UNIX_COMMAND "${cxx_flags}")
            list(APPEND all_opts ${cxx_flags_list})
        endif()
        get_directory_property(dir_opts DIRECTORY "${dir}" COMPILE_OPTIONS)
        if(dir_opts)
            list(APPEND all_opts ${dir_opts})
        endif()
        get_target_property(tgt_opts "${target}" COMPILE_OPTIONS)
        if(tgt_opts)
            list(APPEND all_opts ${tgt_opts})
        endif()
        foreach(opt IN LISTS all_opts)
            if(opt MATCHES "^(SHELL:)?--cce-aicore-arch=(.+)$")
                set(found "${CMAKE_MATCH_2}")
            endif()
        endforeach()
        set(${out_arch} "${found}" PARENT_SCOPE)
    endfunction()

    # Pair a source with a __ccu__ definition with its AIV caller.
    function(_pto_configure_ccu_target target arch)
        get_target_property(target_src_dir "${target}" SOURCE_DIR)
        get_target_property(target_bin_dir "${target}" BINARY_DIR)
        get_target_property(sources "${target}" SOURCES)
        if(NOT sources)
            return()
        endif()

        _pto_find_ccu_sources(ccu_sources single_sources "${target_src_dir}" ${sources})
        if(NOT ccu_sources)
            return()
        endif()

        set(aiv_sources "${sources}")
        list(REMOVE_ITEM aiv_sources ${ccu_sources})
        list(FILTER aiv_sources INCLUDE REGEX "[.](cpp|cc|cxx)$")
        list(LENGTH ccu_sources ccu_count)
        list(LENGTH aiv_sources aiv_count)
        set(generated_dir "${target_bin_dir}/generated/${target}")
        set(outputs)
        set(cxx_pp_flags)
        get_directory_property(dir_cxx_flags DIRECTORY "${target_src_dir}" DEFINITION CMAKE_CXX_FLAGS)
        if(dir_cxx_flags)
            separate_arguments(cxx_pp_flags UNIX_COMMAND "${dir_cxx_flags}")
            list(FILTER cxx_pp_flags INCLUDE REGEX "^(-[DUI].+|-std=)")
        endif()
        set(includes "$<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>")
        set(definitions "$<TARGET_PROPERTY:${target},COMPILE_DEFINITIONS>")
        set(compile_options "$<FILTER:$<TARGET_PROPERTY:${target},COMPILE_OPTIONS>,INCLUDE,^-[DUI].+|^-std=>")
        foreach(ccu_source IN LISTS ccu_sources)
            get_filename_component(ccu_path "${ccu_source}" ABSOLUTE BASE_DIR "${target_src_dir}")
            string(REGEX REPLACE "[.](cpp|cc|cxx)$" "" stem "${ccu_path}")
            set(caller "")
            if(ccu_source IN_LIST single_sources)
                set(caller "${ccu_source}")
            else()
                foreach(aiv_source IN LISTS aiv_sources)
                    get_filename_component(aiv_path "${aiv_source}" ABSOLUTE BASE_DIR "${target_src_dir}")
                    if(aiv_path STREQUAL "${stem}_aiv.cpp")
                        set(caller "${aiv_source}")
                        break()
                    endif()
                endforeach()
                if(caller STREQUAL "")
                    if(ccu_count EQUAL 1 AND aiv_count EQUAL 1)
                        list(GET aiv_sources 0 caller)
                    else()
                        message(FATAL_ERROR "Add ${stem}_aiv.cpp alongside ${ccu_source} in target ${target}")
                    endif()
                endif()
            endif()
            get_filename_component(caller_path "${caller}" ABSOLUTE BASE_DIR "${target_src_dir}")
            get_filename_component(caller_dir "${caller_path}" DIRECTORY)
            get_filename_component(name "${stem}" NAME)
            set(header "${generated_dir}/${name}.hpp")
            set(lowered "${generated_dir}/${name}.cpp")
            if(header IN_LIST outputs)
                message(FATAL_ERROR "Duplicate CCU source basename ${name} in target ${target}")
            endif()
            set(paired_args)
            if(NOT ccu_source IN_LIST single_sources)
                set(ccu_output "${generated_dir}/paired/${name}.cpp")
                get_filename_component(ccu_dir "${ccu_path}" DIRECTORY)
                set_source_files_properties("${ccu_output}" TARGET_DIRECTORY "${target}"
                    PROPERTIES GENERATED TRUE INCLUDE_DIRECTORIES "${ccu_dir}")
                set(paired_args OUTPUT_CCU "${ccu_output}")
                list(APPEND sources "${ccu_output}")
                list(APPEND outputs "${ccu_output}")
            endif()
            _pto_generate_ccu_fusion(
                ARCH "${arch}"
                SOURCE "${ccu_source}"
                AIV_SOURCE "${caller}"
                SOURCE_DIR "${target_src_dir}"
                BINARY_DIR "${target_bin_dir}"
                OUTPUT_HEADER "${header}"
                OUTPUT_AIV "${lowered}"
                ${paired_args}
                PREPROCESS_OPTIONS
                    ${cxx_pp_flags}
                    "$<$<BOOL:${includes}>:-I$<JOIN:${includes},\n-I>>"
                    "$<$<BOOL:${definitions}>:-D$<JOIN:${definitions},\n-D>>"
                    "$<$<BOOL:${compile_options}>:$<JOIN:${compile_options},\n>>")
            set_source_files_properties("${header}"
                TARGET_DIRECTORY "${target}"
                PROPERTIES GENERATED TRUE)
            set_source_files_properties("${lowered}"
                TARGET_DIRECTORY "${target}"
                PROPERTIES
                    GENERATED TRUE
                    INCLUDE_DIRECTORIES "${caller_dir}")
            list(REMOVE_ITEM sources "${ccu_source}" "${caller}")
            list(APPEND sources "${lowered}")
            list(APPEND outputs "${header}" "${lowered}")
        endforeach()

        set_property(TARGET "${target}" PROPERTY SOURCES "${sources}")
        add_custom_target(${target}_ccu_fusion DEPENDS ${outputs})
        add_dependencies("${target}" ${target}_ccu_fusion)
        target_include_directories("${target}" PUBLIC "${generated_dir}")
    endfunction()

    function(_pto_auto_ccu_finalize dir)
        get_directory_property(dir_auto DIRECTORY "${dir}" DEFINITION PTO_AUTO_CCU)
        get_directory_property(targets DIRECTORY "${dir}" BUILDSYSTEM_TARGETS)
        foreach(target IN LISTS targets)
            get_target_property(done "${target}" _PTO_CCU_CONFIGURED)
            if(done)
                continue()
            endif()
            get_target_property(target_type "${target}" TYPE)
            if(NOT target_type MATCHES "^(STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY|OBJECT_LIBRARY|EXECUTABLE)$")
                continue()
            endif()
            get_target_property(target_auto "${target}" PTO_AUTO_CCU)
            if(target_auto STREQUAL "target_auto-NOTFOUND")
                set(enabled "${dir_auto}")
            else()
                set(enabled "${target_auto}")
            endif()
            if(NOT enabled)
                continue()
            endif()
            _pto_extract_cce_arch("${target}" "${dir}" arch)
            if(NOT arch STREQUAL "")
                set_property(TARGET "${target}" PROPERTY _PTO_CCU_CONFIGURED TRUE)
                _pto_configure_ccu_target("${target}" "${arch}")
            endif()
        endforeach()

        get_directory_property(subdirs DIRECTORY "${dir}" SUBDIRECTORIES)
        foreach(subdir IN LISTS subdirs)
            _pto_auto_ccu_finalize("${subdir}")
        endforeach()
    endfunction()
endif()

get_directory_property(_pto_auto_ccu_hooked DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" _PTO_AUTO_CCU_HOOKED)
if(NOT _pto_auto_ccu_hooked)
    set_property(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY _PTO_AUTO_CCU_HOOKED TRUE)
    cmake_language(DEFER DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        CALL _pto_auto_ccu_finalize "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
