//! Coarse body parts for collision locality / display, from joint names.
//!
//! Port of Unity `BodyParts.OfBone` (BodyAnimator.cs). The 9 parts (ids are stable):
//!
//! | id | name             | SOMA joints                                                          |
//! |----|------------------|----------------------------------------------------------------------|
//! | 0  | core             | Root, Hips, Spine*, Chest, Neck*, Head, HeadEnd, Jaw, eyes, *Shoulder (clavicles) |
//! | 1  | upper arm L      | LeftArm                                                              |
//! | 2  | forearm+hand L   | LeftForeArm, LeftHand, all finger joints                             |
//! | 3  | upper arm R      | RightArm                                                             |
//! | 4  | forearm+hand R   | RightForeArm, RightHand, all finger joints                           |
//! | 5  | leg L            | LeftLeg (thigh), LeftShin                                            |
//! | 6  | leg R            | RightLeg (thigh), RightShin                                          |
//! | 7  | foot L           | LeftFoot, LeftToeBase, LeftToeEnd                                    |
//! | 8  | foot R           | RightFoot, RightToeBase, RightToeEnd                                 |
//!
//! A vertex belongs to the part with the largest summed skin weight.

use crate::skin::Skin;

pub const CORE: u8 = 0;
pub const UPPER_ARM_L: u8 = 1;
pub const LOWER_ARM_L: u8 = 2;
pub const UPPER_ARM_R: u8 = 3;
pub const LOWER_ARM_R: u8 = 4;
pub const LEG_L: u8 = 5;
pub const LEG_R: u8 = 6;
pub const FOOT_L: u8 = 7;
pub const FOOT_R: u8 = 8;
pub const PART_COUNT: usize = 9;

pub const PART_NAMES: [&str; PART_COUNT] = [
    "core",
    "upper arm L",
    "forearm+hand L",
    "upper arm R",
    "forearm+hand R",
    "leg L",
    "leg R",
    "foot L",
    "foot R",
];

/// Part of a joint, by name (Left/Right or l_/_l prefixes and suffixes; names without a side are core).
pub fn part_of_joint(bone: &str) -> u8 {
    let n = bone.to_lowercase();
    let side: i32 = if n.contains("left") || n.starts_with("l_") || n.ends_with("_l") || n.ends_with(".l") {
        0
    } else if n.contains("right") || n.starts_with("r_") || n.ends_with("_r") || n.ends_with(".r") {
        1
    } else {
        -1
    };
    if side < 0 {
        return CORE;
    }
    let has = |keys: &[&str]| keys.iter().any(|k| n.contains(k));
    let l = side == 0;
    if has(&["foot", "toe", "ball"]) {
        return if l { FOOT_L } else { FOOT_R };
    }
    if has(&["forearm", "lowerarm", "hand", "finger", "thumb", "index", "middle", "ring", "pinky", "wrist"]) {
        return if l { LOWER_ARM_L } else { LOWER_ARM_R };
    }
    if has(&["shoulder", "clavicle"]) {
        return CORE;
    }
    if has(&["arm", "elbow"]) {
        return if l { UPPER_ARM_L } else { UPPER_ARM_R };
    }
    if has(&["leg", "thigh", "shin", "calf", "knee"]) {
        return if l { LEG_L } else { LEG_R };
    }
    CORE
}

pub fn joint_parts<S: AsRef<str>>(names: &[S]) -> Vec<u8> {
    names.iter().map(|n| part_of_joint(n.as_ref())).collect()
}

/// Dominant part per vertex (largest summed weight; ties go to the lower id).
pub fn vertex_parts(skin: &Skin, joint_part: &[u8]) -> Vec<u8> {
    (0..skin.vertex_count())
        .map(|v| {
            let mut sum = [0f32; PART_COUNT];
            for k in 0..skin.joints[v].len() {
                let w = skin.weights[v][k];
                if w == 0.0 {
                    break;
                }
                let j = skin.joints[v][k] as usize;
                let p = joint_part.get(j).copied().unwrap_or(CORE) as usize;
                sum[p] += w;
            }
            let mut best = 0;
            for p in 1..PART_COUNT {
                if sum[p] > sum[best] {
                    best = p;
                }
            }
            best as u8
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soma_joint_names() {
        let cases = [
            ("Root", CORE),
            ("Hips", CORE),
            ("Spine1", CORE),
            ("Head", CORE),
            ("Jaw", CORE),
            ("LeftEye", CORE),
            ("LeftShoulder", CORE),
            ("RightShoulder", CORE),
            ("LeftArm", UPPER_ARM_L),
            ("RightArm", UPPER_ARM_R),
            ("LeftForeArm", LOWER_ARM_L),
            ("RightHand", LOWER_ARM_R),
            ("LeftHandThumb2", LOWER_ARM_L),
            ("RightHandPinky4", LOWER_ARM_R),
            ("LeftLeg", LEG_L),
            ("LeftShin", LEG_L),
            ("RightLeg", LEG_R),
            ("RightShin", LEG_R),
            ("LeftFoot", FOOT_L),
            ("LeftToeBase", FOOT_L),
            ("RightToeEnd", FOOT_R),
        ];
        for (n, p) in cases {
            assert_eq!(part_of_joint(n), p, "{n}");
        }
    }

    #[test]
    fn dominant_part() {
        // joint 0 = Hips (core), joint 1 = LeftArm
        let s = Skin::from_dense(&[0.4, 0.6, 0.9, 0.1], 2, 2);
        let jp = joint_parts(&["Hips", "LeftArm"]);
        assert_eq!(vertex_parts(&s, &jp), vec![UPPER_ARM_L, CORE]);
    }
}
