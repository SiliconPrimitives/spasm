//! HSA AQL packet formats and AMD hardware signal layout (64-byte aligned).

use std::mem::size_of;
use std::sync::atomic::{AtomicI64, AtomicU16};

pub const HSA_PACKET_TYPE_INVALID: u16 = 1;
pub const HSA_PACKET_TYPE_KERNEL_DISPATCH: u16 = 2;
pub const HSA_PACKET_TYPE_BARRIER_AND: u16 = 3;

pub const HSA_FENCE_SCOPE_NONE: u16 = 0;
pub const HSA_FENCE_SCOPE_AGENT: u16 = 1;
pub const HSA_FENCE_SCOPE_SYSTEM: u16 = 2;

pub const AMD_SIGNAL_KIND_USER: i64 = 1;

/// Build an AQL packet `header` word with explicit acquire/release fence scopes.
#[inline]
pub const fn aql_header_scopes(
    packet_type: u16,
    barrier: bool,
    acquire_scope: u16,
    release_scope: u16,
) -> u16 {
    (packet_type & 0xFF)
        | ((barrier as u16) << 8)
        | ((acquire_scope & 0x3) << 9)
        | ((release_scope & 0x3) << 11)
}

/// Build an AQL packet `header` word with system-wide acquire/release fences.
#[inline]
pub const fn aql_header(packet_type: u16, barrier: bool) -> u16 {
    aql_header_scopes(
        packet_type,
        barrier,
        HSA_FENCE_SCOPE_SYSTEM,
        HSA_FENCE_SCOPE_SYSTEM,
    )
}

/// 64-byte AMD HSA user signal polled/decremented by the Command Processor.
#[repr(C, align(64))]
pub struct AmdSignal {
    pub kind: i64,
    pub value: AtomicI64,
    pub event_mailbox_ptr: u64,
    pub event_id: u32,
    pub reserved1: u32,
    pub start_ts: u64,
    pub end_ts: u64,
    pub queue_ptr: u64,
    pub reserved3: [u32; 2],
}
const _: () = assert!(size_of::<AmdSignal>() == 64);

/// 64-byte HSA AQL Barrier-AND packet.
#[repr(C, align(64))]
pub struct HsaBarrierAndPacket {
    pub header: AtomicU16,
    pub reserved0: u16,
    pub reserved1: u32,
    pub dep_signal: [u64; 5],
    pub reserved2: u64,
    pub completion_signal: u64,
}
const _: () = assert!(size_of::<HsaBarrierAndPacket>() == 64);

/// 64-byte HSA AQL Kernel Dispatch packet.
#[repr(C, align(64))]
pub struct HsaKernelDispatchPacket {
    pub header: AtomicU16,
    pub setup: u16,
    pub workgroup_size_x: u16,
    pub workgroup_size_y: u16,
    pub workgroup_size_z: u16,
    pub reserved0: u16,
    pub grid_size_x: u32,
    pub grid_size_y: u32,
    pub grid_size_z: u32,
    pub private_segment_size: u32,
    pub group_segment_size: u32,
    pub kernel_object: u64,
    pub kernarg_address: u64,
    pub reserved2: u64,
    pub completion_signal: u64,
}
const _: () = assert!(size_of::<HsaKernelDispatchPacket>() == 64);
