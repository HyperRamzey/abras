//! AprilTag3 `tag36h11` payload decoding for the square-fiducial metric anchor.
//!
//! The codewords and the cell layout are taken from the official AprilTag family
//! implementation (`AprilRobotics/apriltag`, `tag36h11.c`; BSD-3-Clause, Copyright
//! (C) 2013-2016 The Regents of The University of Michigan). `tag36h11` is an 8x8
//! cell tag: a one-cell black border around 36 data cells. The data bits are **not**
//! row-major; the family lays them out in a spiral (the `BIT_POS` table), and the
//! codeword is assembled most-significant bit first in that order.
//!
//! Decoding samples the 36 cell centres through the homography fitted to the four
//! outer-border corners, thresholds them against the mean of the black border ring
//! and the white ring just outside it, and matches the 36-bit word against the 587
//! family codewords under all four 90-degree rotations, correcting up to
//! [`MAX_HAMMING`] bits (AprilTag's default correction budget).
//!
//! This is an optional payload read: the metric anchor only needs the outer quad,
//! so a failed decode leaves the anchor untouched.

// The codeword table and bit layout are derived from AprilTag's `tag36h11.c`:
//
// Copyright (C) 2013-2016, The Regents of The University of Michigan.
// All rights reserved.
// This software was developed in the APRIL Robotics Lab under the
// direction of Edwin Olson, ebolson@umich.edu. This software may be
// available under alternative licensing terms; contact the address above.
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
// ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
// ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
// The views and conclusions contained in the software and documentation are those
// of the authors and should not be interpreted as representing official policies,
// either expressed or implied, of the Regents of The University of Michigan.

use serde::{Deserialize, Serialize};

/// Bits corrected per tag. AprilTag's `apriltag_detector_add_family` default is 2.
pub const MAX_HAMMING: u32 = 2;

/// Cells across the black border (`tag36h11`'s `width_at_border`).
const BORDER_CELLS: usize = 8;
const MASK36: u64 = (1_u64 << 36) - 1;

/// `(x, y)` cell coordinates of the 36 data bits, in codeword order (MSB first),
/// exactly as `tag36h11.c` declares `bit_x` / `bit_y`.
const BIT_POS: [(u8, u8); 36] = [
    (1, 1),
    (2, 1),
    (3, 1),
    (4, 1),
    (5, 1),
    (2, 2),
    (3, 2),
    (4, 2),
    (3, 3),
    (6, 1),
    (6, 2),
    (6, 3),
    (6, 4),
    (6, 5),
    (5, 2),
    (5, 3),
    (5, 4),
    (4, 3),
    (6, 6),
    (5, 6),
    (4, 6),
    (3, 6),
    (2, 6),
    (5, 5),
    (4, 5),
    (3, 5),
    (4, 4),
    (1, 6),
    (1, 5),
    (1, 4),
    (1, 3),
    (1, 2),
    (2, 5),
    (2, 4),
    (2, 3),
    (3, 4),
];

/// The 587 `tag36h11` codewords, in tag-ID order (official family table).
pub const TAG36H11_CODES: [u64; 587] = [
    0x0000000d7e00984b_u64,
    0x0000000dda664ca7_u64,
    0x0000000dc4a1c821_u64,
    0x0000000e17b470e9_u64,
    0x0000000ef91d01b1_u64,
    0x0000000f429cdd73_u64,
    0x000000005da29225_u64,
    0x00000001106cba43_u64,
    0x0000000223bed79d_u64,
    0x000000021f51213c_u64,
    0x000000033eb19ca6_u64,
    0x00000003f76eb0f8_u64,
    0x0000000469a97414_u64,
    0x000000045dcfe0b0_u64,
    0x00000004a6465f72_u64,
    0x000000051801db96_u64,
    0x00000005eb946b4e_u64,
    0x000000068a7cc2ec_u64,
    0x00000006f0ba2652_u64,
    0x000000078765559d_u64,
    0x000000087b83d129_u64,
    0x000000086cc4a5c5_u64,
    0x00000008b64df90f_u64,
    0x00000009c577b611_u64,
    0x0000000a3810f2f5_u64,
    0x0000000af4d75b83_u64,
    0x0000000b59a03fef_u64,
    0x0000000bb1096f85_u64,
    0x0000000d1b92fc76_u64,
    0x0000000d0dd509d2_u64,
    0x0000000e2cfda160_u64,
    0x00000002ff497c63_u64,
    0x000000047240671b_u64,
    0x00000005047a2e55_u64,
    0x0000000635ca87c7_u64,
    0x0000000691254166_u64,
    0x000000068f43d94a_u64,
    0x00000006ef24bdb6_u64,
    0x00000008cdd8f886_u64,
    0x00000009de96b718_u64,
    0x0000000aff6e5a8a_u64,
    0x0000000bae46f029_u64,
    0x0000000d225b6d59_u64,
    0x0000000df8ba8c01_u64,
    0x0000000e3744a22f_u64,
    0x0000000fbb59375d_u64,
    0x000000018a916828_u64,
    0x000000022f29c1ba_u64,
    0x0000000286887d58_u64,
    0x000000041392322e_u64,
    0x000000075d18ecd1_u64,
    0x000000087c302743_u64,
    0x00000008c6317ba9_u64,
    0x00000009e40f36d7_u64,
    0x0000000c0e5a806a_u64,
    0x0000000cc78cb87c_u64,
    0x000000012d2f2d01_u64,
    0x0000000379f36a21_u64,
    0x00000006973f59ac_u64,
    0x00000007789ea9f4_u64,
    0x00000008f1c73e84_u64,
    0x00000008dd287a20_u64,
    0x000000094a4eee4c_u64,
    0x0000000a455379b5_u64,
    0x0000000a9e92987d_u64,
    0x0000000bd25cb40b_u64,
    0x0000000be98d3582_u64,
    0x0000000d3d5972b2_u64,
    0x000000014c53d7c7_u64,
    0x00000004f1796936_u64,
    0x00000004e71fed1a_u64,
    0x000000066d46fae0_u64,
    0x0000000a55abb933_u64,
    0x0000000ebee1acca_u64,
    0x00000001ad4ba6a4_u64,
    0x0000000305b17571_u64,
    0x0000000553611351_u64,
    0x000000059ca62775_u64,
    0x00000007819cb6a1_u64,
    0x0000000edb7bc9eb_u64,
    0x00000005b2694212_u64,
    0x000000072e12d185_u64,
    0x0000000ed6152e2c_u64,
    0x00000005bcdadbf3_u64,
    0x000000078e0aa0c6_u64,
    0x0000000c60a0b909_u64,
    0x0000000ef9a34b0d_u64,
    0x0000000398a6621a_u64,
    0x0000000a8a27c944_u64,
    0x00000004b564304e_u64,
    0x000000052902b4e2_u64,
    0x0000000857280b56_u64,
    0x0000000a91b2c84b_u64,
    0x0000000e91df939b_u64,
    0x00000001fa405f28_u64,
    0x000000023793ab86_u64,
    0x000000068c17729f_u64,
    0x00000009fbf3b840_u64,
    0x000000036922413c_u64,
    0x00000004eb5f946e_u64,
    0x0000000533fe2404_u64,
    0x000000063de7d35e_u64,
    0x0000000925eddc72_u64,
    0x000000099b8b3896_u64,
    0x0000000aace4c708_u64,
    0x0000000c22994af0_u64,
    0x00000008f1eae41b_u64,
    0x0000000d95fb486c_u64,
    0x000000013fb77857_u64,
    0x00000004fe0983a3_u64,
    0x0000000d559bf8a9_u64,
    0x0000000e1855d78d_u64,
    0x0000000fec8daaad_u64,
    0x000000071ecb6d95_u64,
    0x0000000dc9e50e4c_u64,
    0x0000000ca3a4c259_u64,
    0x0000000740d12bbf_u64,
    0x0000000aeedd18e0_u64,
    0x0000000b509b9c8e_u64,
    0x00000005232fea1c_u64,
    0x000000019282d18b_u64,
    0x000000076c22d67b_u64,
    0x0000000936beb34b_u64,
    0x000000008a5ea8dd_u64,
    0x0000000679eadc28_u64,
    0x0000000a08e119c5_u64,
    0x000000020a6e3e24_u64,
    0x00000007eab9c239_u64,
    0x000000096632c32e_u64,
    0x0000000470d06e44_u64,
    0x00000008a70212fb_u64,
    0x00000000a7e4251b_u64,
    0x00000009ec762cc0_u64,
    0x0000000d8a3a1f48_u64,
    0x0000000db680f346_u64,
    0x00000004a1e93a9d_u64,
    0x0000000638ddc04f_u64,
    0x00000004c2fcc993_u64,
    0x000000001ef28c95_u64,
    0x0000000bf0d9792d_u64,
    0x00000006d27557c3_u64,
    0x0000000623f977f4_u64,
    0x000000035b43be57_u64,
    0x0000000bb0c428d5_u64,
    0x0000000a6f01474d_u64,
    0x00000005a70c9749_u64,
    0x000000020ddabc3b_u64,
    0x00000002eabd78cf_u64,
    0x000000090aa18f88_u64,
    0x0000000a9ea89350_u64,
    0x00000003cdb39b22_u64,
    0x0000000839a08f34_u64,
    0x0000000169bb814e_u64,
    0x00000001a575ab08_u64,
    0x0000000a04d3d5a2_u64,
    0x0000000bf7902f2b_u64,
    0x0000000095a5e65c_u64,
    0x000000092e8fce94_u64,
    0x000000067ef48d12_u64,
    0x00000006400dbcac_u64,
    0x0000000b12d8fb9f_u64,
    0x00000000347f45d3_u64,
    0x0000000b35826f56_u64,
    0x0000000c546ac6e4_u64,
    0x000000081cc35b66_u64,
    0x000000041d14bd57_u64,
    0x00000000c052b168_u64,
    0x00000007d6ce5018_u64,
    0x0000000ab4ed5ede_u64,
    0x00000005af817119_u64,
    0x0000000d1454b182_u64,
    0x00000002badb090b_u64,
    0x000000003fcb4c0c_u64,
    0x00000002f1c28fd8_u64,
    0x000000093608c6f7_u64,
    0x00000004c93ba2b5_u64,
    0x000000007d950a5d_u64,
    0x0000000e54b3d3fc_u64,
    0x000000015560cf9d_u64,
    0x0000000189e4958a_u64,
    0x000000062140e9d2_u64,
    0x0000000723bc1cdb_u64,
    0x00000002063f26fa_u64,
    0x0000000fa08ab19f_u64,
    0x00000007955641db_u64,
    0x0000000646b01daa_u64,
    0x000000071cd427cc_u64,
    0x000000009a42f7d4_u64,
    0x0000000717edc643_u64,
    0x000000015eb94367_u64,
    0x00000008392e6bb2_u64,
    0x0000000832408542_u64,
    0x00000002b9b874be_u64,
    0x0000000b21f4730d_u64,
    0x0000000b5d8f24c9_u64,
    0x00000007dbaf6931_u64,
    0x00000001b4e33629_u64,
    0x000000013452e710_u64,
    0x0000000e974af612_u64,
    0x00000001df61d29a_u64,
    0x000000099f2532ad_u64,
    0x0000000e50ec71b4_u64,
    0x00000005df0a36e8_u64,
    0x00000004934e4cea_u64,
    0x0000000e34a0b4bd_u64,
    0x0000000b7b26b588_u64,
    0x00000000f255118d_u64,
    0x0000000d0c8fa31e_u64,
    0x000000006a50c94f_u64,
    0x0000000f28aa9f06_u64,
    0x0000000131d194d8_u64,
    0x0000000622e3da79_u64,
    0x0000000ac7478303_u64,
    0x0000000c8f2521d7_u64,
    0x00000006c9c881f5_u64,
    0x000000049e38b60a_u64,
    0x0000000513d8df65_u64,
    0x0000000d7c2b0785_u64,
    0x00000009f6f9d75a_u64,
    0x00000009f6966020_u64,
    0x00000001e1a54e33_u64,
    0x0000000c04d63419_u64,
    0x0000000946e04cd7_u64,
    0x00000001bdac5902_u64,
    0x000000056469b830_u64,
    0x0000000ffad59569_u64,
    0x000000086970e7d8_u64,
    0x00000008a4b41e12_u64,
    0x0000000ad4688e3b_u64,
    0x000000085f8f5df4_u64,
    0x0000000d833a0893_u64,
    0x00000002a36fdd7c_u64,
    0x0000000d6a857cf2_u64,
    0x00000008829bc35c_u64,
    0x00000005e50d79bc_u64,
    0x0000000fbb8035e4_u64,
    0x0000000c1a95bebf_u64,
    0x0000000036b0baf8_u64,
    0x0000000e0da964ea_u64,
    0x0000000b6483689b_u64,
    0x00000007c8e2f4c1_u64,
    0x00000005b856a23b_u64,
    0x00000002fc183995_u64,
    0x0000000e914b6d70_u64,
    0x0000000b31041969_u64,
    0x00000001bb478493_u64,
    0x0000000063e2b456_u64,
    0x0000000f2a082b9c_u64,
    0x00000008e5e646ea_u64,
    0x000000008172f8f6_u64,
    0x00000000dacd923e_u64,
    0x0000000e5dcf0e2e_u64,
    0x0000000bf9446bae_u64,
    0x00000004822d50d1_u64,
    0x000000026e710bf5_u64,
    0x0000000b90ba2a24_u64,
    0x0000000f3b25aa73_u64,
    0x0000000809ad589b_u64,
    0x000000094cc1e254_u64,
    0x00000005334a3adb_u64,
    0x0000000592886b2f_u64,
    0x0000000bf64704aa_u64,
    0x0000000566dbf24c_u64,
    0x000000072203e692_u64,
    0x000000064e61e809_u64,
    0x0000000d7259aad6_u64,
    0x00000007b924aedc_u64,
    0x00000002df2184e8_u64,
    0x0000000353d1eca7_u64,
    0x0000000fce30d7ce_u64,
    0x0000000f7b0f436e_u64,
    0x000000057e8d8f68_u64,
    0x00000008c79e60db_u64,
    0x00000009c8362b2b_u64,
    0x000000063a5804f2_u64,
    0x00000009298353dc_u64,
    0x00000006f98a71c8_u64,
    0x0000000a5731f693_u64,
    0x000000021ca5c870_u64,
    0x00000001c2107fd3_u64,
    0x00000006181f6c39_u64,
    0x000000019e574304_u64,
    0x0000000329937606_u64,
    0x0000000043d5c70d_u64,
    0x00000009b18ff162_u64,
    0x00000008e2ccfebf_u64,
    0x000000072b7b9b54_u64,
    0x00000009b71f4f3c_u64,
    0x0000000935d7393e_u64,
    0x000000065938881a_u64,
    0x00000006a5bd6f2d_u64,
    0x0000000a19783306_u64,
    0x0000000e6472f4d7_u64,
    0x000000081163df5a_u64,
    0x0000000a838e1cbd_u64,
    0x0000000982748477_u64,
    0x0000000050c54feb_u64,
    0x00000000d82fbb58_u64,
    0x00000002c4c72799_u64,
    0x000000097d259ad6_u64,
    0x000000022d9a43ed_u64,
    0x0000000fdb162a9f_u64,
    0x00000000cb4a727d_u64,
    0x00000004fae2e371_u64,
    0x0000000535b5be8b_u64,
    0x000000048795908a_u64,
    0x0000000ce7c18962_u64,
    0x00000004ea154d80_u64,
    0x000000050c064889_u64,
    0x00000008d97fc75d_u64,
    0x0000000c8bd9ec61_u64,
    0x000000083ee8e8bb_u64,
    0x0000000c8431419a_u64,
    0x00000001aa78079d_u64,
    0x00000008111aa4a5_u64,
    0x0000000dfa3a69fe_u64,
    0x000000051630d83f_u64,
    0x00000002d930fb3f_u64,
    0x00000002133116e5_u64,
    0x0000000ae5395522_u64,
    0x0000000bc07a4e8a_u64,
    0x000000057bf08ba0_u64,
    0x00000006cb18036a_u64,
    0x0000000f0e2e4b75_u64,
    0x00000003eb692b6f_u64,
    0x0000000d8178a3fa_u64,
    0x0000000238cce6a6_u64,
    0x0000000e97d5cdd7_u64,
    0x0000000fe10d8d5e_u64,
    0x0000000b39584a1d_u64,
    0x0000000ca03536fd_u64,
    0x0000000aa61f3998_u64,
    0x000000072ff23ec2_u64,
    0x000000015aa7d770_u64,
    0x000000057a3a1282_u64,
    0x0000000d1f3902dc_u64,
    0x00000006554c9388_u64,
    0x0000000fd01283c7_u64,
    0x0000000e8baa42c5_u64,
    0x000000072cee6adf_u64,
    0x0000000f6614b3fa_u64,
    0x000000095c3778a2_u64,
    0x00000007da4cea7a_u64,
    0x0000000d18a5912c_u64,
    0x0000000d116426e5_u64,
    0x000000027c17bc1c_u64,
    0x0000000b95b53bc1_u64,
    0x0000000c8f937a05_u64,
    0x0000000ed220c9bd_u64,
    0x00000000c97d72ab_u64,
    0x00000008fb1217ae_u64,
    0x000000025ca8a5a1_u64,
    0x0000000b261b871b_u64,
    0x00000001bef0a056_u64,
    0x0000000806a51179_u64,
    0x0000000eed249145_u64,
    0x00000003f82aeceb_u64,
    0x0000000cc56e9acf_u64,
    0x00000002e78d01eb_u64,
    0x0000000102cee17f_u64,
    0x000000037caad3d5_u64,
    0x000000016ac5b1ee_u64,
    0x00000002af164ece_u64,
    0x0000000d4cd81dc9_u64,
    0x000000012263a7e7_u64,
    0x000000057ac7d117_u64,
    0x00000009391d9740_u64,
    0x00000007aedaa77f_u64,
    0x00000009675a3c72_u64,
    0x0000000277f25191_u64,
    0x0000000ebb6e64b9_u64,
    0x00000007ad3ef747_u64,
    0x000000012759b181_u64,
    0x0000000948257d4d_u64,
    0x0000000b63a850f6_u64,
    0x00000003a52a8f75_u64,
    0x00000004a019532c_u64,
    0x0000000a021a7529_u64,
    0x0000000cc661876d_u64,
    0x00000004085afd05_u64,
    0x0000000e7048e089_u64,
    0x00000003f979cdc6_u64,
    0x0000000d9da9071b_u64,
    0x0000000ed2fc5b68_u64,
    0x000000079d64c3a1_u64,
    0x0000000fd44e2361_u64,
    0x00000008eea46a74_u64,
    0x000000042233b9c2_u64,
    0x0000000ae4d1765d_u64,
    0x00000007303a094c_u64,
    0x00000002d7033abe_u64,
    0x00000003dcc2b0b4_u64,
    0x00000000f0967d09_u64,
    0x000000006f0cd7de_u64,
    0x000000009807aca0_u64,
    0x00000003a295cad3_u64,
    0x00000002b106b202_u64,
    0x00000003f38a828e_u64,
    0x000000078af46596_u64,
    0x0000000bda2dc713_u64,
    0x00000009a8c8c9d9_u64,
    0x00000006a0f2ddce_u64,
    0x0000000a76af6fe2_u64,
    0x0000000086f66fa4_u64,
    0x0000000d52d63f8d_u64,
    0x000000089f7a6e73_u64,
    0x0000000cc6b23362_u64,
    0x0000000b4ebf3c39_u64,
    0x0000000564f300fa_u64,
    0x0000000e8de3a706_u64,
    0x000000079a033b61_u64,
    0x0000000765e160c5_u64,
    0x0000000a266a4f85_u64,
    0x0000000a68c38c24_u64,
    0x0000000dca0711fb_u64,
    0x000000085fba85ba_u64,
    0x000000037a207b46_u64,
    0x0000000158fcc4d0_u64,
    0x00000000569d79b3_u64,
    0x00000007b1a25555_u64,
    0x0000000a8ae22468_u64,
    0x00000007c592bdfd_u64,
    0x00000000c59a5f66_u64,
    0x0000000b1115daa3_u64,
    0x0000000f17c87177_u64,
    0x00000006769d766b_u64,
    0x00000002b637356d_u64,
    0x000000013d8685ac_u64,
    0x0000000f24cb6ec0_u64,
    0x00000000bd0b56d1_u64,
    0x000000042ff0e26d_u64,
    0x0000000b41609267_u64,
    0x000000096f9518af_u64,
    0x0000000c56f96636_u64,
    0x00000004a8e10349_u64,
    0x0000000863512171_u64,
    0x0000000ea455d86c_u64,
    0x0000000bd0e25279_u64,
    0x0000000e65e3f761_u64,
    0x000000036c84a922_u64,
    0x000000085fd1b38f_u64,
    0x0000000657c91539_u64,
    0x000000015033fe04_u64,
    0x000000009051c921_u64,
    0x0000000ab27d80d8_u64,
    0x0000000f92f7d0a1_u64,
    0x00000008eb6bb737_u64,
    0x000000010b5b0f63_u64,
    0x00000006c9c7ad63_u64,
    0x0000000f66fe70ae_u64,
    0x0000000ca579bd92_u64,
    0x0000000956198e4d_u64,
    0x000000029e4405e5_u64,
    0x0000000e44eb885c_u64,
    0x000000041612456c_u64,
    0x0000000ea45e0abf_u64,
    0x0000000d326529bd_u64,
    0x00000007b2c33cef_u64,
    0x000000080bc9b558_u64,
    0x00000007169b9740_u64,
    0x0000000c37f99209_u64,
    0x000000031ff6dab9_u64,
    0x0000000c795190ed_u64,
    0x0000000a7636e95f_u64,
    0x00000009df075841_u64,
    0x000000055a083932_u64,
    0x0000000a7cbdf630_u64,
    0x0000000409ea4ef0_u64,
    0x000000092a1991b6_u64,
    0x00000004b078dee9_u64,
    0x0000000ae18ce9e4_u64,
    0x00000005a6e1ef35_u64,
    0x00000001a403bd59_u64,
    0x000000031ea70a83_u64,
    0x00000002bc3c4f3a_u64,
    0x00000005c921b3cb_u64,
    0x0000000042da05c5_u64,
    0x00000001f667d16b_u64,
    0x0000000416a368cf_u64,
    0x0000000fbc0a7a3b_u64,
    0x00000009419f0c7c_u64,
    0x000000081be2fa03_u64,
    0x000000034e2c172f_u64,
    0x000000028648d8ae_u64,
    0x0000000c7acbb885_u64,
    0x000000045f31eb6a_u64,
    0x0000000d1cfc0a7b_u64,
    0x000000042c4d260d_u64,
    0x0000000cf6584097_u64,
    0x000000094b132b14_u64,
    0x00000003c5c5df75_u64,
    0x00000008ae596fef_u64,
    0x0000000aea8054eb_u64,
    0x00000000ae9cc573_u64,
    0x0000000496fb731b_u64,
    0x0000000ebf105662_u64,
    0x0000000af9c83a37_u64,
    0x0000000c0d64cd6b_u64,
    0x00000007b608159a_u64,
    0x0000000e74431642_u64,
    0x0000000d6fb9d900_u64,
    0x0000000291e99de0_u64,
    0x000000010500ba9a_u64,
    0x00000005cd05d037_u64,
    0x0000000a87254fb2_u64,
    0x00000009d7824a37_u64,
    0x00000008b2c7b47c_u64,
    0x000000030c788145_u64,
    0x00000002f4e5a8be_u64,
    0x0000000badb884da_u64,
    0x0000000026e0d5c9_u64,
    0x00000006fdbaa32e_u64,
    0x000000034758eb31_u64,
    0x0000000565cd1b4f_u64,
    0x00000002bfd90fb0_u64,
    0x0000000093052a6b_u64,
    0x0000000d3c13c4b9_u64,
    0x00000002daea43bf_u64,
    0x0000000a279762bc_u64,
    0x0000000f1bd9f22c_u64,
    0x00000004b7fec94f_u64,
    0x0000000545761d5a_u64,
    0x00000007327df411_u64,
    0x00000001b52a442e_u64,
    0x000000049b0ce108_u64,
    0x000000024c764bc8_u64,
    0x0000000374563045_u64,
    0x0000000a3e8f91c6_u64,
    0x00000000e6bd2241_u64,
    0x0000000e0e52ee3c_u64,
    0x000000007e8e3caa_u64,
    0x000000096c2b7372_u64,
    0x000000033acbdfda_u64,
    0x0000000b15d91e54_u64,
    0x0000000464759ac1_u64,
    0x00000006886a1998_u64,
    0x000000057f5d3958_u64,
    0x00000005a1f5c1f5_u64,
    0x00000000b58158ad_u64,
    0x0000000e712053fb_u64,
    0x00000005352ddb25_u64,
    0x0000000414b98ea0_u64,
    0x000000074f89f546_u64,
    0x000000038a56b3c3_u64,
    0x000000038db0dc17_u64,
    0x0000000aa016a755_u64,
    0x0000000dc72366f5_u64,
    0x00000000cee93d75_u64,
    0x0000000b2fe7a56b_u64,
    0x0000000a847ed390_u64,
    0x00000008713ef88c_u64,
    0x0000000a217cc861_u64,
    0x00000008bca25d7b_u64,
    0x0000000455526818_u64,
    0x0000000ea3a7a180_u64,
    0x0000000a9536e5e0_u64,
    0x00000009b64a1975_u64,
    0x00000005bfc756bc_u64,
    0x0000000046aa169b_u64,
    0x000000053a17f76f_u64,
    0x00000004d6815274_u64,
    0x0000000cca9cf3f6_u64,
    0x00000004013fcb8b_u64,
    0x00000003d26cdfa5_u64,
    0x00000005786231f7_u64,
    0x00000007d4ab09ab_u64,
    0x0000000960b5ffbc_u64,
    0x00000008914df0d4_u64,
    0x00000002fc6f2213_u64,
    0x0000000ac235637e_u64,
    0x0000000151b28ed3_u64,
    0x000000046f79b6db_u64,
    0x00000001382e0c9f_u64,
    0x000000053abf983a_u64,
    0x0000000383c47ade_u64,
    0x00000003fcf88978_u64,
    0x0000000eb9079df7_u64,
    0x000000009af0714d_u64,
    0x0000000da19d1bb7_u64,
    0x00000009a02749f8_u64,
    0x00000001c62dab9b_u64,
    0x00000001a137e44b_u64,
    0x00000002867718c7_u64,
    0x000000035815525b_u64,
    0x00000007cd35c550_u64,
    0x00000002164f73a0_u64,
    0x0000000e8b772fe0_u64,
];

/// A successfully decoded `tag36h11` payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodedTag36h11 {
    /// Tag ID in `0..587`.
    pub id: u16,
    /// Number of 90-degree rotations applied to the sampled word before it matched
    /// (AprilTag's `rotation` convention; 0 means the quad order was already canonical).
    pub rotation: u8,
}

impl DecodedTag36h11 {
    /// Reorder the image-space outer-quad corners `[TL, TR, BR, BL]` — the same `corners`
    /// passed to [`decode_tag36h11`], ordered as the edge detector supplies them — into the
    /// tag's **canonical print order**: element `i` is the image position of the tag's own
    /// corner `i` (`0 = tag top-left`, `1 = top-right`, `2 = bottom-right`, `3 = bottom-left`).
    ///
    /// A tag whose sampled word needed `r` quarter-turns ([`Self::rotation`]) to match the
    /// family codeword is the unrotated tag turned `r` quarter-turns in the image: its print
    /// corner `i` lies on image corner `(i + r) mod 4`. A pose fitted from the raw image order
    /// therefore rotates the tag frame by `r * 90` degrees about its normal; fitting it from
    /// this order recovers the tag's own frame.
    pub fn canonical_corners(&self, corners: [[f64; 2]; 4]) -> [[f64; 2]; 4] {
        if tag_rotation_ignore_sabotage() {
            return corners;
        }
        let r = (self.rotation % 4) as usize;
        let mut out = corners;
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = corners[(i + r) % 4];
        }
        out
    }
}

/// Pure predicate for this module's sabotage switches: only the exact strings `1` and `true`
/// enable a leg (same contract as `dng.rs`).
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// `ABRAS_SABOTAGE_TAG36H11_CODES=1|true` perturbs the decoder's lookup table so tag 0
/// collides onto tag 1. The rendered inputs in the tests still come from the published
/// [`TAG36H11_CODES`] table, so the round trip and the family min-distance check are shown
/// red when the decoder does not consult the real codebook. Unit-test only.
#[cfg(test)]
#[inline]
fn codebook_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_TAG36H11_CODES")
                .ok()
                .as_deref(),
        )
    })
}

#[cfg(not(test))]
#[inline]
fn codebook_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_TAG36H11_HAMMING=1|true` widens the correction budget from
/// [`MAX_HAMMING`] to three bits, so `rejects_a_codeword_outside_the_correction_budget` is
/// shown red: a three-bit corruption that AprilTag must reject decodes as its source tag.
/// Unit-test only.
#[cfg(test)]
#[inline]
fn hamming_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_TAG36H11_HAMMING")
                .ok()
                .as_deref(),
        )
    })
}

#[cfg(not(test))]
#[inline]
fn hamming_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_TAG36H11_ROTATION=1|true` reports the next quarter turn instead of the
/// rotation that actually matched. The `rotation` field is part of the decoder's public
/// contract, so `decodes_all_four_orientations_of_known_tags` asserts it rather than only
/// printing it; this leg is what shows that assertion red. Unit-test only.
#[cfg(test)]
#[inline]
fn rotation_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_TAG36H11_ROTATION")
                .ok()
                .as_deref(),
        )
    })
}

#[cfg(not(test))]
#[inline]
fn rotation_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_TAG_ROTATION_IGNORE=1|true` makes
/// [`DecodedTag36h11::canonical_corners`] return the image-order quad unchanged, so
/// `canonical_corners_follow_all_four_tag_rotations` is shown red: the reordered quad is no
/// longer the tag's print order at nonzero rotations. Unit-test only.
#[cfg(test)]
#[inline]
fn tag_rotation_ignore_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_TAG_ROTATION_IGNORE")
                .ok()
                .as_deref(),
        )
    })
}

#[cfg(not(test))]
#[inline]
fn tag_rotation_ignore_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_TAG36H11_SELF_ROT=1|true` replaces tag 2 with its four-fold
/// rotation-symmetric completion: self-distance 0 while the distance to every other tag stays
/// at the family minimum of 11, so `codebook_is_a_valid_36h11_family` passes its cross-id
/// assertion and is shown red at the self-rotation assertion. Unit-test only.
#[cfg(test)]
#[inline]
fn self_rotation_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_TAG36H11_SELF_ROT")
                .ok()
                .as_deref(),
        )
    })
}

#[cfg(not(test))]
#[inline]
fn self_rotation_sabotage() -> bool {
    false
}

/// The published `tag36h11` codeword the decoder compares against. Shipped builds index the
/// table directly; the codebook sabotage is a test-only perturbation of that lookup.
#[inline]
fn tag36h11_code(id: usize) -> u64 {
    if codebook_sabotage() && id == 0 {
        return TAG36H11_CODES[1];
    }
    if self_rotation_sabotage() && id == 2 {
        // Symmetrize code 2 under the 9-bit quarter-turn: the result maps onto itself under
        // every rotation (self-distance 0) yet remains 11 bits from every other family word.
        let mut word = TAG36H11_CODES[2];
        for _ in 0..3 {
            word |= rotate90_36(word);
        }
        return word;
    }
    TAG36H11_CODES[id]
}

/// Decode a `tag36h11` from the four outer black-border corners `[TL, TR, BR, BL]`
/// (the same ordering [`crate::scan::calibrate_square_fiducial_anchor`] uses).
///
/// Returns `None` when the quad is degenerate, the border/white contrast is too low,
/// a cell falls outside the image, or no codeword is within [`MAX_HAMMING`] bits.
pub fn decode_tag36h11(
    luma: &[f64],
    width: usize,
    height: usize,
    corners: [[f64; 2]; 4],
) -> Option<DecodedTag36h11> {
    if width == 0 || height == 0 || luma.len() < width * height {
        return None;
    }
    let h = homography_unit_to_quad(&corners)?;

    // Black reference: the one-cell border ring.
    let mut black = Vec::with_capacity(4 * (BORDER_CELLS - 1));
    for gy in 0..BORDER_CELLS {
        for gx in 0..BORDER_CELLS {
            let border = gx == 0 || gy == 0 || gx == BORDER_CELLS - 1 || gy == BORDER_CELLS - 1;
            if !border {
                continue;
            }
            if let Some(v) = sample_cell(luma, width, height, &h, gx as f64 + 0.5, gy as f64 + 0.5)
            {
                black.push(v);
            }
        }
    }
    // White reference: the ring immediately outside the black border (cell -0.5 and 8.5).
    let mut white = Vec::with_capacity(4 * BORDER_CELLS);
    for k in 0..BORDER_CELLS {
        let c = k as f64 + 0.5;
        let edge = BORDER_CELLS as f64 + 0.5;
        for &(gx, gy) in &[(-0.5, c), (edge, c), (c, -0.5), (c, edge)] {
            if let Some(v) = sample_cell(luma, width, height, &h, gx, gy) {
                white.push(v);
            }
        }
    }
    if black.is_empty() || white.is_empty() {
        return None;
    }
    let mean_black = black.iter().sum::<f64>() / black.len() as f64;
    let mean_white = white.iter().sum::<f64>() / white.len() as f64;
    if mean_white - mean_black < 0.02 {
        return None;
    }
    let threshold = 0.5 * (mean_black + mean_white);

    let mut code = 0_u64;
    for &(bx, by) in &BIT_POS {
        let v = sample_cell(luma, width, height, &h, bx as f64 + 0.5, by as f64 + 0.5)?;
        code = (code << 1) | u64::from(v > threshold);
    }

    // Try the four 90-degree rotations, exactly as AprilTag's quick_decode_codeword.
    let max_hamming = if hamming_sabotage() {
        MAX_HAMMING + 1
    } else {
        MAX_HAMMING
    };
    let mut rotated = code;
    for rotation in 0..4_u8 {
        let mut best: Option<(u32, u16)> = None;
        for id in 0..TAG36H11_CODES.len() {
            let distance = (tag36h11_code(id) ^ rotated).count_ones();
            let improves = match best {
                None => true,
                Some((best_distance, _)) => distance < best_distance,
            };
            if distance <= max_hamming && improves {
                best = Some((distance, id as u16));
            }
        }
        if let Some((_, id)) = best {
            let rotation = if rotation_sabotage() {
                (rotation + 1) % 4
            } else {
                rotation
            };
            return Some(DecodedTag36h11 { id, rotation });
        }
        rotated = rotate90_36(rotated);
    }
    None
}

/// AprilTag's `rotate90(w, 36)`: `(w << 9) | (w >> 27)`, masked to 36 bits.
fn rotate90_36(w: u64) -> u64 {
    ((w << 9) | (w >> 27)) & MASK36
}

/// Homography mapping the unit square `(0,0)..(1,1)` to the quad
/// `[TL, TR, BR, BL]`; returns `[h0..h7]` with `h8 = 1`.
///
/// `pub(crate)` so the metric-anchor calibration can decompose the same homography for its
/// perspective-correct scale and orthogonality checks (tag decoding and card calibration must
/// agree on the mapping).
pub(crate) fn homography_unit_to_quad(corners: &[[f64; 2]; 4]) -> Option<[f64; 8]> {
    const UV: [(f64, f64); 4] = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    let mut a = [[0.0_f64; 9]; 8];
    for i in 0..4 {
        let (u, v) = UV[i];
        let (x, y) = (corners[i][0], corners[i][1]);
        a[2 * i] = [u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x, x];
        a[2 * i + 1] = [0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y, y];
    }
    for col in 0..8 {
        let mut pivot = col;
        for row in (col + 1)..8 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        if pivot != col {
            a.swap(pivot, col);
        }
        for row in (col + 1)..8 {
            let f = a[row][col] / a[col][col];
            if f == 0.0 {
                continue;
            }
            for c in col..9 {
                a[row][c] -= f * a[col][c];
            }
        }
    }
    let mut h = [0.0_f64; 8];
    for col in (0..8).rev() {
        let mut sum = a[col][8];
        for c in (col + 1)..8 {
            sum -= a[col][c] * h[c];
        }
        h[col] = sum / a[col][col];
    }
    Some(h)
}

/// Project a point in cell coordinates `(gx, gy)` (0..8 across the black border)
/// through the homography and bilinearly sample the luma image.
fn sample_cell(
    luma: &[f64],
    width: usize,
    height: usize,
    h: &[f64; 8],
    gx: f64,
    gy: f64,
) -> Option<f64> {
    let u = gx / BORDER_CELLS as f64;
    let v = gy / BORDER_CELLS as f64;
    let denom = h[6] * u + h[7] * v + 1.0;
    if denom.abs() < 1e-12 {
        return None;
    }
    let px = (h[0] * u + h[1] * v + h[2]) / denom;
    let py = (h[3] * u + h[4] * v + h[5]) / denom;
    if !px.is_finite() || !py.is_finite() {
        return None;
    }
    if px < 0.0 || py < 0.0 || px > (width - 1) as f64 || py > (height - 1) as f64 {
        return None;
    }
    let x0 = px.floor() as usize;
    let y0 = py.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = px - x0 as f64;
    let ty = py - y0 as f64;
    let top = luma[y0 * width + x0] + tx * (luma[y0 * width + x1] - luma[y0 * width + x0]);
    let bot = luma[y1 * width + x0] + tx * (luma[y1 * width + x1] - luma[y1 * width + x0]);
    Some(top + ty * (bot - top))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Render a 36-bit data word as an 8x8 cell grid with a one-cell white margin.
    /// `rotation` rotates the tag counter-clockwise in the image.
    fn render_code(
        code: u64,
        rotation: u8,
        scale: usize,
    ) -> (Vec<f64>, usize, usize, [[f64; 2]; 4]) {
        let margin = scale; // one white cell on each side
        let side = BORDER_CELLS * scale;
        let w = side + 2 * margin;
        let h = w;
        let mut img = vec![1.0_f64; w * h];
        // Invert BIT_POS into a cell -> bit-index map.
        let mut data = [[None; BORDER_CELLS]; BORDER_CELLS];
        for (i, &(bx, by)) in BIT_POS.iter().enumerate() {
            data[by as usize][bx as usize] = Some(35 - i);
        }
        for gy in 0..BORDER_CELLS {
            for gx in 0..BORDER_CELLS {
                // Rotate the source cell by `rotation` quarter turns (CCW in image).
                let (sx, sy) = match rotation % 4 {
                    0 => (gx, gy),
                    1 => (gy, BORDER_CELLS - 1 - gx),
                    2 => (BORDER_CELLS - 1 - gx, BORDER_CELLS - 1 - gy),
                    _ => (BORDER_CELLS - 1 - gy, gx),
                };
                let is_white = match data[sy][sx] {
                    Some(bit) => (code >> bit) & 1 == 1,
                    None => false, // border cell
                };
                let v = if is_white { 1.0 } else { 0.0 };
                for py in 0..scale {
                    for px in 0..scale {
                        img[(margin + gy * scale + py) * w + margin + gx * scale + px] = v;
                    }
                }
            }
        }
        let x0 = margin as f64;
        let x1 = (margin + side) as f64;
        let corners = [[x0, x0], [x1, x0], [x1, x1], [x0, x1]];
        (img, w, h, corners)
    }

    /// Render a published `tag36h11` codeword by ID.
    fn render_tag(id: u16, rotation: u8, scale: usize) -> (Vec<f64>, usize, usize, [[f64; 2]; 4]) {
        render_code(TAG36H11_CODES[id as usize], rotation, scale)
    }

    /// The generator's tag-frame -> image map: where `render_code` draws the tag-frame point
    /// `(u, v)` of the unit square for a rendered `rotation`, in image pixels. This is the
    /// inverse of `render_code`'s destination -> source cell lookup, so it is derived from the
    /// encoder's grid rather than from the decoder.
    fn rendered_tag_point(rotation: u8, image_corners: &[[f64; 2]; 4], u: f64, v: f64) -> [f64; 2] {
        let (u, v) = match rotation % 4 {
            0 => (u, v),
            1 => (1.0 - v, u),
            2 => (1.0 - u, 1.0 - v),
            _ => (v, 1.0 - u),
        };
        let x0 = image_corners[0][0];
        let y0 = image_corners[0][1];
        let x1 = image_corners[2][0];
        let y1 = image_corners[2][1];
        [x0 + u * (x1 - x0), y0 + v * (y1 - y0)]
    }

    /// The generator's tag-print corner positions `[tag TL, tag TR, tag BR, tag BL]` in image
    /// pixels, from the same map that drew the bitmap.
    fn rendered_print_corners(rotation: u8, image_corners: &[[f64; 2]; 4]) -> [[f64; 2]; 4] {
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            .map(|(u, v)| rendered_tag_point(rotation, image_corners, u, v))
    }

    #[test]
    fn decodes_all_four_orientations_of_known_tags() {
        for &id in &[0_u16, 1, 42, 586] {
            for rotation in 0..4_u8 {
                let (img, w, h, corners) = render_tag(id, rotation, 12);
                let decoded = decode_tag36h11(&img, w, h, corners)
                    .unwrap_or_else(|| panic!("tag {id} at rotation {rotation} failed to decode"));
                assert_eq!(decoded.id, id, "rotation {rotation} decoded the wrong ID");
                assert_eq!(
                    decoded.rotation, rotation,
                    "tag {id} rendered at image rotation {rotation} decoded as rotation {}",
                    decoded.rotation
                );
                println!(
                    "id={id} image_rotation={rotation} -> decoded rotation={}",
                    decoded.rotation
                );
            }
        }
    }

    /// A tag rendered at each of the 0/90/180/270 orientations must decode to the same payload,
    /// and [`DecodedTag36h11::canonical_corners`] must order the quad so that element `i` is
    /// always the tag's own corner `i`: the exact mapping is image corner `(i + r) mod 4`, and
    /// the homography through the canonical order must place the tag's unit square on the pixels
    /// the renderer used. Returning the raw image order at a nonzero rotation fails both.
    #[test]
    fn canonical_corners_follow_all_four_tag_rotations() {
        let id = 23_u16;
        let scale = 12;
        let (_, _, _, base) = render_tag(id, 0, scale);
        for rotation in 0..4_u8 {
            let (img, w, h, corners) = render_tag(id, rotation, scale);
            let decoded = decode_tag36h11(&img, w, h, corners)
                .unwrap_or_else(|| panic!("tag {id} at rotation {rotation} failed to decode"));
            assert_eq!(decoded.id, id, "rotation {rotation} decoded the wrong ID");
            assert_eq!(
                decoded.rotation, rotation,
                "tag {id} at rotation {rotation} decoded with the wrong word rotation"
            );

            let r = rotation as usize;
            let expected = [
                base[r % 4],
                base[(1 + r) % 4],
                base[(2 + r) % 4],
                base[(3 + r) % 4],
            ];
            let canonical = decoded.canonical_corners(corners);
            assert_eq!(
                canonical, expected,
                "rotation {rotation}: canonical_corners must be the tag print order \
                 [tag TL, TR, BR, BL], i.e. image corners (i + {r}) mod 4"
            );

            // Pose: the homography fitted through the canonical order maps the tag's own unit
            // square onto the rendered tag, using the generator's tag-frame -> image map.
            let hom = homography_unit_to_quad(&canonical)
                .unwrap_or_else(|| panic!("rotation {rotation}: canonical quad is degenerate"));
            for &(u, v) in &[
                (0.0, 0.0),
                (1.0, 0.0),
                (1.0, 1.0),
                (0.0, 1.0),
                (0.25, 0.5),
                (0.7, 0.2),
            ] {
                let denom = hom[6] * u + hom[7] * v + 1.0;
                let projected = [
                    (hom[0] * u + hom[1] * v + hom[2]) / denom,
                    (hom[3] * u + hom[4] * v + hom[5]) / denom,
                ];
                let want = rendered_tag_point(rotation, &corners, u, v);
                assert!(
                    (projected[0] - want[0]).abs() <= 1e-9
                        && (projected[1] - want[1]).abs() <= 1e-9,
                    "rotation {rotation}: tag-frame ({u}, {v}) projects to {projected:?}, \
                     renderer placed it at {want:?}"
                );
            }
        }
    }

    /// Rotation round-trip invariant: a payload encoded into the cell grid and rendered at each
    /// of the 0/90/180/270 rotations must decode back to the same payload, and
    /// [`DecodedTag36h11::canonical_corners`] must reproduce the generator's own tag-print
    /// corners at every rotation (decoder ordering agrees with encoder geometry, not just with
    /// a rotation-count formula).
    ///
    /// `ABRAS_SABOTAGE_TAG_ROTATION_IGNORE=1` makes the canonical-corner half red at nonzero
    /// rotations; `ABRAS_SABOTAGE_TAG36H11_CODES=1` makes the payload half red for tag 0.
    #[test]
    fn payload_round_trips_through_all_four_rendered_rotations() {
        let scale = 12;
        for &id in &[0_u16, 1, 2, 23, 42, 128, 293, 585, 586] {
            for rotation in 0..4_u8 {
                let (img, w, h, corners) = render_tag(id, rotation, scale);
                let decoded = decode_tag36h11(&img, w, h, corners)
                    .unwrap_or_else(|| panic!("tag {id} at rotation {rotation} failed to decode"));
                assert_eq!(
                    decoded.id, id,
                    "tag {id} rendered at rotation {rotation} round-tripped to id {}",
                    decoded.id
                );
                assert_eq!(
                    decoded.rotation, rotation,
                    "tag {id} at rotation {rotation} decoded with the wrong word rotation"
                );
                assert_eq!(
                    decoded.canonical_corners(corners),
                    rendered_print_corners(rotation, &corners),
                    "tag {id} at rotation {rotation}: canonical corners must equal the \
                     generator's tag-print corners"
                );
            }
        }
    }

    #[test]
    fn square_fiducial_detector_reads_the_tag_payload() {
        // End-to-end through the edge-based detector: it supplies the quad, the
        // decoder supplies the payload. Rotation is not asserted because the
        // detector's corner order is geometric, not the tag's canonical order.
        for rotation in 0..4_u8 {
            let (img, w, h, _) = render_tag(23, rotation, 14);
            let anchor = crate::scan::detect_square_fiducial_in_image(&img, w, h, 40.0)
                .unwrap_or_else(|e| panic!("detector failed at rotation {rotation}: {e}"));
            let tag = anchor
                .tag36h11
                .unwrap_or_else(|| panic!("no payload at rotation {rotation}"));
            assert_eq!(tag.id, 23, "wrong ID at rotation {rotation}");
        }
    }

    #[test]
    fn rejects_a_low_contrast_quad_and_out_of_image_cells() {
        let (mut img, w, h, corners) = render_tag(7, 0, 10);
        // Flatten the tag to uniform white: no black/white contrast.
        img.fill(1.0);
        assert!(decode_tag36h11(&img, w, h, corners).is_none());
        // Push the quad entirely outside the image.
        let outside = [
            [1e6, 1e6],
            [1e6 + 50.0, 1e6],
            [1e6 + 50.0, 1e6 + 50.0],
            [1e6, 1e6 + 50.0],
        ];
        assert!(decode_tag36h11(&img, w, h, outside).is_none());
    }

    /// The published `tag36h11` family property the two-bit correction budget relies on:
    /// 587 distinct 36-bit words whose Hamming distance to every other word — under every
    /// relative rotation — is at least 11, and at least 12 to their own rotations. A
    /// corrupted or substituted table entry breaks this test.
    #[test]
    fn codebook_is_a_valid_36h11_family() {
        let codes: Vec<u64> = (0..TAG36H11_CODES.len()).map(tag36h11_code).collect();
        assert_eq!(codes.len(), 587);
        let unique: std::collections::HashSet<u64> = codes.iter().copied().collect();
        assert_eq!(unique.len(), codes.len(), "codewords must be distinct");
        assert!(
            codes.iter().all(|&c| c < (1u64 << 36)),
            "every codeword is a 36-bit value"
        );
        let mut min_cross = u32::MAX;
        let mut min_self = u32::MAX;
        for i in 0..codes.len() {
            let mut ri = codes[i];
            for r in 0..4 {
                if r > 0 {
                    min_self = min_self.min((codes[i] ^ ri).count_ones());
                }
                for &cj in &codes[(i + 1)..] {
                    let mut rj = cj;
                    for _ in 0..4 {
                        min_cross = min_cross.min((ri ^ rj).count_ones());
                        rj = rotate90_36(rj);
                    }
                }
                ri = rotate90_36(ri);
            }
        }
        assert!(
            min_cross >= 11,
            "two tags are only {min_cross} bits apart under rotation (family minimum is 11)"
        );
        assert!(
            min_self >= 12,
            "a tag is only {min_self} bits from its own rotation (family minimum is 12)"
        );
        println!("36h11 family: {min_cross} cross-id bits, {min_self} self-rotation bits");
    }

    /// A valid-looking tag whose data cells are three bits away from every published codeword
    /// (at every rotation) is outside AprilTag's two-bit correction budget and must be refused,
    /// never snapped to its nearest neighbour.
    #[test]
    fn rejects_a_codeword_outside_the_correction_budget() {
        let corrupted = TAG36H11_CODES[11] ^ 0b111;
        let (img, w, h, corners) = render_code(corrupted, 0, 12);
        assert!(
            decode_tag36h11(&img, w, h, corners).is_none(),
            "a 3-bit corruption of tag 11 must not decode (budget is {MAX_HAMMING} bits)"
        );
        // Control: the uncorrupted codeword decodes, so the refusal above comes from the
        // correction budget and not from a broken render.
        let (img, w, h, corners) = render_tag(11, 0, 12);
        assert_eq!(
            decode_tag36h11(&img, w, h, corners).map(|t| (t.id, t.rotation)),
            Some((11, 0))
        );
    }
}
