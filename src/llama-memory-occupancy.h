#pragma once

#include <cstdint>
#include <limits>

// how full the KV memory of a context is; in a header of its own because llama-ext.h, which llama-graph.h includes,
// returns it by value
struct llama_memory_kv_occupancy {
    uint64_t occupied_cells = 0;
    uint64_t capacity_cells = 0;
    bool     supported      = false;

    static llama_memory_kv_occupancy supported_cells(uint64_t occupied, uint64_t capacity) {
        if (occupied > capacity) {
            return {};
        }
        return { occupied, capacity, true };
    }

    void add(const llama_memory_kv_occupancy & other) {
        if (!supported || occupied_cells > capacity_cells || !other.supported ||
            other.occupied_cells > other.capacity_cells ||
            other.occupied_cells > std::numeric_limits<uint64_t>::max() - occupied_cells ||
            other.capacity_cells > std::numeric_limits<uint64_t>::max() - capacity_cells) {
            occupied_cells = 0;
            capacity_cells = 0;
            supported      = false;
            return;
        }

        occupied_cells += other.occupied_cells;
        capacity_cells += other.capacity_cells;
    }
};
