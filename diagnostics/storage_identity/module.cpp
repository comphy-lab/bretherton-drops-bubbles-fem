// Read-only observations of live, externally owned native objects.
// Labels are meaningful only within one call. This module neither establishes
// complete ownership nor permits a storage update or numerical operation.
#include <nanobind/nanobind.h>
#include "nodes.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace nb = nanobind;
namespace {
constexpr size_t limit = 4096;

void bounded(size_t count) {
    if (count > limit)
        throw std::invalid_argument("observation limit exceeded");
}

unsigned index(nb::handle item) {
    if (!PyLong_CheckExact(item.ptr()))
        throw std::invalid_argument("an exact nonnegative integer is required");
    const auto value = PyLong_AsUnsignedLong(item.ptr());
    if (PyErr_Occurred())
        throw nb::python_error();
    if (value > UINT32_MAX)
        throw std::out_of_range("index exceeds native unsigned range");
    return static_cast<unsigned>(value);
}

struct Slot {
    const oomph::Data *data;
    unsigned history;
    unsigned component;
};

Slot checked_slot(nb::handle request) {
    if (!PyTuple_CheckExact(request.ptr()) || nb::len(request) != 3)
        throw std::invalid_argument("a (Data, history, component) tuple is required");
    auto tuple = nb::borrow<nb::tuple>(request);
    if (!nb::isinstance<oomph::Data>(tuple[0]))
        throw nb::type_error("an OomphData object is required");
    auto *data = nb::cast<const oomph::Data *>(tuple[0]);
    if (!data || !data->time_stepper_pt())
        throw std::invalid_argument("Data has no timestepper");
    // A borrowed copied wrapper alone does not establish backing-storage life.
    if (data->is_a_copy())
        throw std::invalid_argument("copied or hijacked Data is unsupported");
    const unsigned history = index(tuple[1]);
    const unsigned component = index(tuple[2]);
    if (history >= data->ntstorage() || component >= data->nvalue())
        throw std::out_of_range("history or component is outside Data storage");
    return {data, history, component};
}

nb::list partition(nb::list requests) {
    bounded(requests.size());
    std::vector<Slot> slots;
    slots.reserve(requests.size());
    for (auto request : requests)
        slots.push_back(checked_slot(request));
    std::unordered_map<const double *, size_t> labels;
    nb::list result;
    for (const auto &slot : slots) {
        const double *value = slot.data->value_pt(slot.history, slot.component);
        if (!value)
            throw std::invalid_argument("unavailable native storage");
        auto [where, inserted] = labels.emplace(value, labels.size());
        std::uint64_t bits;
        static_assert(sizeof(bits) == sizeof(*value));
        std::memcpy(&bits, value, sizeof(bits));
        result.append(nb::make_tuple(where->second, bits));
    }
    return result;
}

nb::list constraints_present(nb::list nodes) {
    bounded(nodes.size());
    nb::list result;
    for (auto object : nodes) {
        if (!nb::isinstance<pyoomph::Node>(object))
            throw nb::type_error("a Node object is required");
        auto *node = nb::cast<const pyoomph::Node *>(object);
        if (!node)
            throw std::invalid_argument("live Node is required");
        result.append(node->get_additional_dof_constraints() != nullptr);
    }
    return result;
}

nb::list external_counts(nb::list elements) {
    bounded(elements.size());
    nb::list result;
    for (auto object : elements) {
        if (!nb::isinstance<oomph::GeneralisedElement>(object))
            throw nb::type_error("a GeneralisedElement object is required");
        auto *element = nb::cast<const oomph::GeneralisedElement *>(object);
        if (!element)
            throw std::invalid_argument("live GeneralisedElement is required");
        result.append(element->nexternal_data());
    }
    return result;
}
} // namespace

NB_MODULE(_pressure_storage_identity, module) {
    // These APIs exist in nanobind 2.9.2, nb_types.h and nb_class.h.
    // A different domain/ABI has no registered types in this registry.
    const auto check_layout = [](nb::handle type, size_t size, size_t alignment) {
        if (!type.is_valid() || !nb::type_check(type) ||
            nb::type_size(type) != size || nb::type_align(type) != alignment)
            throw nb::import_error("native type registry or layout mismatch");
    };
    check_layout(nb::type<oomph::Data>(), sizeof(oomph::Data), alignof(oomph::Data));
    check_layout(nb::type<pyoomph::Node>(), sizeof(pyoomph::Node), alignof(pyoomph::Node));
    check_layout(nb::type<oomph::GeneralisedElement>(), sizeof(oomph::GeneralisedElement),
                 alignof(oomph::GeneralisedElement));
    module.doc() = "Bounded read-only metadata. Caller must keep owning Problem/Mesh alive, "
                   "with no adaptation, remeshing, resize or teardown between wrapper acquisition "
                   "and these calls. Wrappers alone do not ensure native lifetime. "
                   "No storage certificate, restoration or production admission.";
    module.attr("max_items") = limit;
    module.attr("copied_data_supported") = false;
    module.attr("source_commit") = PYOOMPH_VERIFIED_SOURCE_COMMIT;
    module.attr("core_sha256") = PYOOMPH_VERIFIED_CORE_SHA256;
    module.attr("module_source_sha256") = PYOOMPH_MODULE_SOURCE_SHA256;
    module.attr("cmake_source_sha256") = PYOOMPH_CMAKE_SOURCE_SHA256;
    module.attr("nanobind_abi_tag") = nb::detail::abi_tag();
    module.def("partition", &partition,
               "Return call-local alias labels and raw binary64 bits for live owned Data.");
    module.def("constraints_present", &constraints_present,
               "Observe additional-constraint presence on live owned nodes.");
    module.def("external_counts", &external_counts,
               "Observe raw GeneralisedElement Nexternal_data. This deliberately does not use "
               "the Python ODE-adjusted nexternal_data binding.");
}
