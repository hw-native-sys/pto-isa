/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// Typed kernel messages for the opt-in scalar MSGB transport.
#ifndef PTO_MESSAGE_HPP_
#define PTO_MESSAGE_HPP_

#include "linx_msgb.h"

namespace pto {

enum class MsgWaitPolicy : uint8_t { WaitEvent = 0, Spin = 1 };

namespace detail {

template <typename...>
using void_t = void;

template <bool Cond, typename T = void>
struct enable_if {};
template <typename T>
struct enable_if<true, T> {
    using type = T;
};
template <bool Cond, typename T = void>
using enable_if_t = typename enable_if<Cond, T>::type;

template <typename T, typename U>
struct is_same {
    static constexpr bool value = false;
};
template <typename T>
struct is_same<T, T> {
    static constexpr bool value = true;
};

template <typename T>
struct remove_cv {
    using type = T;
};
template <typename T>
struct remove_cv<const T> {
    using type = T;
};
template <typename T>
struct remove_cv<volatile T> {
    using type = T;
};
template <typename T>
struct remove_cv<const volatile T> {
    using type = T;
};
template <typename T>
using remove_cv_t = typename remove_cv<T>::type;

template <typename T>
struct remove_ref {
    using type = T;
};
template <typename T>
struct remove_ref<T&> {
    using type = T;
};
template <typename T>
struct remove_ref<T&&> {
    using type = T;
};
template <typename T>
using remove_cvref_t = remove_cv_t<typename remove_ref<T>::type>;

template <typename T>
struct is_cv_qualified {
    static constexpr bool value = false;
};
template <typename T>
struct is_cv_qualified<const T> {
    static constexpr bool value = true;
};
template <typename T>
struct is_cv_qualified<volatile T> {
    static constexpr bool value = true;
};
template <typename T>
struct is_cv_qualified<const volatile T> {
    static constexpr bool value = true;
};

template <typename T>
struct is_integral_type {
    static constexpr bool value = false;
};
template <>
struct is_integral_type<char> {
    static constexpr bool value = true;
};
template <>
struct is_integral_type<signed char> {
    static constexpr bool value = true;
};
template <>
struct is_integral_type<unsigned char> {
    static constexpr bool value = true;
};
#if defined(__cpp_char8_t)
template <>
struct is_integral_type<char8_t> {
    static constexpr bool value = true;
};
#endif
template <>
struct is_integral_type<char16_t> {
    static constexpr bool value = true;
};
template <>
struct is_integral_type<char32_t> {
    static constexpr bool value = true;
};
template <>
struct is_integral_type<wchar_t> {
    static constexpr bool value = true;
};
template <>
struct is_integral_type<short> {
    static constexpr bool value = true;
};
template <>
struct is_integral_type<unsigned short> {
    static constexpr bool value = true;
};
template <>
struct is_integral_type<int> {
    static constexpr bool value = true;
};
template <>
struct is_integral_type<unsigned int> {
    static constexpr bool value = true;
};
template <>
struct is_integral_type<long> {
    static constexpr bool value = true;
};
template <>
struct is_integral_type<unsigned long> {
    static constexpr bool value = true;
};
template <>
struct is_integral_type<long long> {
    static constexpr bool value = true;
};
template <>
struct is_integral_type<unsigned long long> {
    static constexpr bool value = true;
};

template <typename T>
constexpr bool is_tag_scalar_v = is_integral_type<T>::value || __is_enum(T);

template <typename U, bool IsEnum = __is_enum(U)>
struct numeric_tag_type {
    using type = U;
};
template <typename U>
struct numeric_tag_type<U, true> {
    using type = __underlying_type(U);
};

template <typename TagT>
constexpr uint64_t tag_wire_bits(TagT value)
{
    using raw_t = remove_cv_t<typename numeric_tag_type<TagT>::type>;
    const uint64_t mask = sizeof(raw_t) == sizeof(uint64_t) ? UINT64_MAX : ((UINT64_C(1) << (sizeof(raw_t) * 8)) - 1);
    return static_cast<uint64_t>(static_cast<raw_t>(value)) & mask;
}

template <typename T>
const T& declval_cref() noexcept;

template <typename T>
struct is_member_ptr {
    static constexpr bool value = false;
};
template <typename Class, typename Member>
struct is_member_ptr<Member Class::*> {
    static constexpr bool value = true;
};

template <typename T, typename = void>
struct has_static_tag {
    static constexpr bool value = false;
};
template <typename T>
struct has_static_tag<T, void_t<decltype(T::kMsgTag)>> {
    static constexpr bool value = true;
};

template <typename T, typename = void>
struct has_tag_member {
    static constexpr bool value = false;
};
template <typename T>
struct has_tag_member<T, void_t<decltype(&T::tag), decltype(&declval_cref<T>().tag)>> {
    static constexpr bool value = is_member_ptr<decltype(&T::tag)>::value;
};

struct tag_layout_info {
    size_t offset;
    size_t size;
    uint64_t wire_bits;
};

template <typename T, bool HasStaticTag = has_static_tag<T>::value>
struct validate_static_tag {
    static constexpr bool enabled = false;
    static constexpr bool valid = true;
    static constexpr bool matches(const T&) { return true; }
};

template <typename T>
struct validate_static_tag<T, true> {
    static constexpr bool enabled = true;
    static_assert(__is_standard_layout(T), "kMsgTag requires a standard-layout struct or class");
    static_assert(has_tag_member<T>::value, "kMsgTag requires a non-static, non-bitfield payload.tag member");

    template <typename U = T, bool ValidMember = __is_standard_layout(U) && has_tag_member<U>::value>
    struct member_check {
        static constexpr bool valid = false;
        static constexpr tag_layout_info info = {0, 0, 0};
        static constexpr bool matches(const U&) { return false; }
    };

    template <typename U>
    struct member_check<U, true> {
        using tag_type = remove_cv_t<decltype(declval_cref<U>().tag)>;
        using expected_type = remove_cv_t<decltype(U::kMsgTag)>;
        static_assert(
            is_tag_scalar_v<tag_type> && sizeof(tag_type) <= sizeof(uint64_t),
            "payload.tag must be a non-bool integral or enum type up to 64 bits");
        static_assert(is_same<tag_type, expected_type>::value, "kMsgTag and payload.tag must have the same type");

        template <
            typename TagT = tag_type, typename ExpT = expected_type,
            bool SameValid = is_tag_scalar_v<TagT> && sizeof(TagT) <= sizeof(uint64_t) && is_same<TagT, ExpT>::value>
        struct layout_check {
            static constexpr bool valid = false;
            static constexpr tag_layout_info info = {0, 0, 0};
            static constexpr bool equals(const U&) { return false; }
        };

        template <typename TagT, typename ExpT>
        struct layout_check<TagT, ExpT, true> {
            static constexpr bool valid = true;
            static constexpr TagT expected = U::kMsgTag;
            static constexpr tag_layout_info info = {__builtin_offsetof(U, tag), sizeof(TagT), tag_wire_bits(expected)};
            static constexpr bool equals(const U& payload) { return payload.tag == expected; }
        };

        static constexpr bool valid = layout_check<>::valid;
        static constexpr tag_layout_info info = layout_check<>::info;
        static constexpr bool matches(const U& payload) { return layout_check<>::equals(payload); }
    };

    static constexpr bool valid = member_check<>::valid;
    static constexpr tag_layout_info info = member_check<>::info;
    static constexpr bool matches(const T& payload) { return member_check<>::matches(payload); }
};

template <typename T>
constexpr size_t message_word_count()
{
    static_assert(__is_class(T) && __is_trivially_copyable(T), "MSGB requires a trivially copyable struct or class");
    static_assert(sizeof(T) > 0, "MSGB struct must not have zero size");
    static_assert(sizeof(T) <= LINX_MSGB_MAX_WORDS * sizeof(uint64_t), "MSGB payload exceeds 80 bytes");
    constexpr size_t words = (sizeof(T) + sizeof(uint64_t) - 1) / sizeof(uint64_t);
    return words == 0 ? 1 : words;
}

// Keep these bounded copies inline on the freestanding Linx target.
template <size_t Bytes>
inline void copy_message_bytes(void* destination, const void* source)
{
#if defined(__linx_v5) && defined(__clang__)
    __builtin_memcpy_inline(destination, source, Bytes);
#else
    __builtin_memcpy(destination, source, Bytes);
#endif
}

template <typename T>
union message_storage {
    unsigned char uninit;
    T value;
    message_storage() {}
    ~message_storage() {}
};

struct accept_any_message {
    template <typename T>
    constexpr bool operator()(const T&) const
    {
        return true;
    }
};

inline linx_msgb_result claim_or_recover_final(uint32_t msgb_id, linx_msgb_message& message, bool& from_retained_final)
{
    constexpr uint64_t final_claim_seq = UINT64_C(0xffffffffffff);
    from_retained_final = false;
    linx_msgb_result result = linx_msgb_try_claim_on(msgb_id, &message);
    if (result != LINX_MSGB_BUSY) {
        return result;
    }
    if (linx_msgb_read_claim_on(msgb_id, &message) != LINX_MSGB_OK || message.acked != 0 ||
        (message.claim.token & final_claim_seq) != final_claim_seq) {
        return LINX_MSGB_BUSY;
    }
    from_retained_final = true;
    return LINX_MSGB_OK;
}

template <typename T, typename Pred>
inline linx_msgb_result recv_message(uint32_t msgb_id, T& payload, Pred&& accept)
{
    static_assert(!is_cv_qualified<T>::value, "MSGB receive destination must be non-const and non-volatile");
    using clean_t = remove_cv_t<T>;
    constexpr size_t count = message_word_count<clean_t>();
    using tag_check = validate_static_tag<clean_t>;
    constexpr bool has_custom_pred = !is_same<remove_cvref_t<Pred>, accept_any_message>::value;
    constexpr bool needs_preview =
        (tag_check::enabled || has_custom_pred) && __is_class(clean_t) && __is_trivially_copyable(clean_t);

    linx_msgb_message message;
    bool from_retained_final = false;
    linx_msgb_result result = claim_or_recover_final(msgb_id, message, from_retained_final);
    if (result != LINX_MSGB_OK) {
        return result;
    }

    bool matched = (message.count == count);
    if constexpr (needs_preview) {
        if (matched) {
            message_storage<clean_t> candidate;
            copy_message_bytes<sizeof(clean_t)>(__builtin_addressof(candidate.value), message.words);
            const clean_t& view = candidate.value;
            matched = tag_check::matches(view) && static_cast<bool>(static_cast<Pred&&>(accept)(view));
        }
    } else {
        (void)accept;
    }
    if (!matched) {
        if (from_retained_final) {
            return LINX_MSGB_EXHAUSTED;
        }
        result = linx_msgb_release_on(msgb_id, message.claim);
        return result == LINX_MSGB_OK ? LINX_MSGB_BAD_COMMAND : result;
    }
    result = linx_msgb_ack_on(msgb_id, message.claim);
    if (result != LINX_MSGB_OK && result != LINX_MSGB_DUPLICATE) {
        return result;
    }
    result = linx_msgb_release_on(msgb_id, message.claim);
    if (result == LINX_MSGB_OK) {
        copy_message_bytes<sizeof(clean_t)>(__builtin_addressof(payload), message.words);
    }
    return result;
}

template <typename... Ts>
constexpr bool compatible_tag_layouts()
{
    constexpr size_t counts[] = {message_word_count<remove_cv_t<Ts>>()...};
    constexpr tag_layout_info infos[] = {validate_static_tag<remove_cv_t<Ts>>::info...};
    for (size_t i = 0; i < sizeof...(Ts); ++i) {
        for (size_t j = i + 1; j < sizeof...(Ts); ++j) {
            if (counts[i] == counts[j] && (infos[i].offset != infos[j].offset || infos[i].size != infos[j].size)) {
                return false;
            }
        }
    }
    return true;
}

template <typename... Ts>
constexpr bool unique_word_tags()
{
    constexpr size_t counts[] = {message_word_count<remove_cv_t<Ts>>()...};
    constexpr tag_layout_info infos[] = {validate_static_tag<remove_cv_t<Ts>>::info...};
    for (size_t i = 0; i < sizeof...(Ts); ++i) {
        for (size_t j = i + 1; j < sizeof...(Ts); ++j) {
            if (counts[i] == counts[j] && infos[i].wire_bits == infos[j].wire_bits) {
                return false;
            }
        }
    }
    return true;
}

} // namespace detail

template <typename... Ts>
constexpr bool VerifyMessageTags()
{
    static_assert(sizeof...(Ts) > 0, "VerifyMessageTags requires at least one message type");
    (void)sizeof(int[(detail::message_word_count<detail::remove_cv_t<Ts>>() + ... + 1)]);
    static_assert(
        (detail::has_static_tag<detail::remove_cv_t<Ts>>::value && ...),
        "Every multiplexed message type must declare static constexpr kMsgTag");
    if constexpr ((detail::has_static_tag<detail::remove_cv_t<Ts>>::value && ...)) {
        if constexpr ((detail::validate_static_tag<detail::remove_cv_t<Ts>>::valid && ...)) {
            static_assert(
                detail::compatible_tag_layouts<Ts...>(),
                "Same-word-count message types in VerifyMessageTags must place tag at the same byte offset and width");
            static_assert(
                detail::unique_word_tags<Ts...>(),
                "Same-word-count message types in VerifyMessageTags must have distinct kMsgTag wire values");
        }
    }
    return true;
}

// Both endpoints use the same payload type and object representation.
// Spins across LINX_MSGB_BUSY backpressure without BWE (which observes local RX).
template <typename T>
inline linx_msgb_result PTOSendMessage(uint32_t destination, const T& payload)
{
    using clean_t = detail::remove_cv_t<T>;
    constexpr size_t count = detail::message_word_count<clean_t>();
    using tag_check = detail::validate_static_tag<clean_t>;
    if constexpr (tag_check::enabled) {
        if (!tag_check::matches(payload)) {
            return LINX_MSGB_BAD_COMMAND;
        }
    }
    uint64_t words[count];
    words[count - 1] = 0; // Clear the unused bytes of a partial final word.
    detail::copy_message_bytes<sizeof(clean_t)>(words, __builtin_addressof(payload));
    linx_msgb_id id;
    linx_msgb_result result;
    while ((result = linx_msgb_try_send(destination, words, count, &id)) == LINX_MSGB_BUSY) {
    }
    return result;
}

template <typename T>
inline linx_msgb_result PTORecvMessage(uint32_t msgb_id, T& payload)
{
    return detail::recv_message(msgb_id, payload, detail::accept_any_message{});
}

template <typename T>
inline linx_msgb_result PTORecvMessage(uint32_t msgb_id, T& payload, MsgWaitPolicy policy)
{
    linx_msgb_result result;
    while ((result = detail::recv_message(msgb_id, payload, detail::accept_any_message{})) == LINX_MSGB_EMPTY) {
        if (policy == MsgWaitPolicy::WaitEvent) {
            linx_msgb_wait_event_on(msgb_id);
        }
    }
    return result;
}

template <
    typename T, typename Pred,
    typename = detail::enable_if_t<!detail::is_same<detail::remove_cvref_t<Pred>, MsgWaitPolicy>::value>>
inline linx_msgb_result PTORecvMessage(uint32_t msgb_id, T& payload, Pred&& accept)
{
    return detail::recv_message(msgb_id, payload, static_cast<Pred&&>(accept));
}

template <
    typename T, typename Pred,
    typename = detail::enable_if_t<!detail::is_same<detail::remove_cvref_t<Pred>, MsgWaitPolicy>::value>>
inline linx_msgb_result PTORecvMessage(uint32_t msgb_id, T& payload, Pred&& accept, MsgWaitPolicy policy)
{
    linx_msgb_result result;
    while ((result = detail::recv_message(msgb_id, payload, accept)) == LINX_MSGB_EMPTY) {
        if (policy == MsgWaitPolicy::WaitEvent) {
            linx_msgb_wait_event_on(msgb_id);
        }
    }
    return result;
}

} // namespace pto

#if defined(__CPU_SIM)
#include "../pto/cpu/linx/collective_runtime.hpp"
#endif

#endif // PTO_MESSAGE_HPP_
