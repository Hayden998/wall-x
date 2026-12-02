"""Inference-only Dataset V2 prompt mappings."""


class CheckpointTextPrompt:
    ROLE_START = "<|im_start|>"
    ROLE_END = "<|im_end|>"
    STATE_SCHEMA = "<|state_schema|>"

    def __init__(self, params):
        self.cam_name_mapping = params.get("cam_name_mapping", CAM_NAMES)
        self.robot_name_mapping = params.get("robot_name_mapping", ROBOT_NAMES)
        self.freq_mapping = params.get("freq_mapping", {})
        self.embodiment_type_to_name = params.get(
            "embodiment_type_to_name", EMBODIMENT_NAMES
        )
        self.use_relative_action = params.get("use_relative_action", False)
        self.enable_state_schema_prompt = params.get(
            "enable_state_schema_prompt", False
        )

    def _build_embodied_prologue(
        self,
        dataset_name: str,
        cam_mapping: dict[str, str],
        robot_id: str,
        uid: str,
        embodiment_type: str | None = None,
    ) -> str:
        """Build system prompt with embodied info -- matches wall-x exactly."""
        prologue = (
            f"{self.ROLE_START}system\n"
            "You are an embodied vision-language-action (VLA) model "
            "controlling the robot with language instructions."
        )

        # The canonical dataset name controls processing; the preserved raw
        # embodiment type controls the physical robot name shown in the prompt.
        if dataset_name in self.robot_name_mapping:
            if dataset_name in ("x2_normal", "rd_normal", "ex_normal"):
                robot_display = self.embodiment_type_to_name.get(
                    embodiment_type or "",
                    self.robot_name_mapping[dataset_name],
                )
                prologue += f"\n Embodiment: {robot_display}"
            else:
                prologue += f"\n Embodiment: {self.robot_name_mapping[dataset_name]}"

        # Camera setup
        prologue += "\n Camera Setup:"
        for cam_name in cam_mapping.values():
            display = self.cam_name_mapping.get(cam_name, cam_name)
            prologue += f" {display},"

        # Frequency
        freq = self.freq_mapping.get(dataset_name)
        if freq is not None:
            prologue += f"\n Frequency: {freq}HZ"

        # Action space
        if not self.use_relative_action:
            prologue += "\n Action Space: Abs EEF"
        else:
            prologue += "\n Action Space: Rel EEF"
        if self.enable_state_schema_prompt:
            prologue += f"\n Robot State Schema: {self.STATE_SCHEMA}"

        prologue += f"\n{self.ROLE_END}\n"
        return prologue


CAM_NAMES = {
    "face_view": "front view",
    "left_wrist_view": "left wrist view",
    "right_wrist_view": "right wrist view",
    "move1_view": "move view",
    "move2_view": "move view",
    "wall_view": "wall view",
    "top_view": "top view",
    "side_view": "side view",
    "global_view": "global view",
    "camera_left_wrist": "left wrist view",
    "camera_right_wrist": "right wrist view",
    "left_side_view": "left side view",
    "third_view": "third view",
    "right_side_view": "right side view",
}
ROBOT_NAMES = {
    "x2_normal": "Double ARX",
    "rd_normal": "X2 UMI",
    "ex_normal": "EX001",
    "abc_130k": "yam",
    "fractal": "Google Robot",
    "bridge_data_v2": "WidowX",
    "droid": "Single Franka",
    "DobbE": "Hello Stretch Robot",
    "UMI-biarm": "UMI",
    "austin_buds": "Single Franka",
    "austin_sailor": "Single Franka",
    "austin_sirius": "Single Franka",
    "bc_z": "Google Robot",
    "berkeley_autolab_ur5": "Single UR",
    "berkeley_cable_routing": "Single Franka",
    "berkeley_fanuc_manipulation": "FANUC Robot",
    "dlr_edan_shared_control": "DLR Robot",
    "fmb": "Single Franka",
    "furniture_bench": "Single Franka",
    "jaco_play": "Jackal Robot",
    "stanford_hydra": "Single Franka",
    "stanford_kuka_multimodal": "Kuka iiwa",
    "taco_play": "Single Franka",
    "utaustin_mutex": "Single Franka",
    "agibotworld_alpha": "AGIBOT",
    "AgiBotWorldChallenge-2026": "AGIBOT",
    "libero_all": "Single Franka",
    "libero_spatial": "Single Franka",
    "libero_object": "Single Franka",
    "libero_goal": "Single Franka",
    "libero_10": "Single Franka",
    "physical-intelligence/libero": "Single Franka",
    "molmoact2_selfcollect": "Single Franka",
    "robochallenge_Franka": "Single Franka",
    "robochallenge_UR5": "Single UR",
    "robochallenge_aloha": "Double Aloha",
    "robochallenge_arx5": "Single ARX",
    "Table30v2_UR5": "Single UR",
    "Table30v2_aloha": "Double Aloha",
    "Table30v2_arx5": "Single ARX",
    "Table30v2_w1": "DOS-W1",
    "widowx": "WidowX",
    "google_robot": "Google Robot",
    "robotwin_arx5": "Double ARX",
    "robotwin_franka": "Double Franka",
    "robotwin_piper": "Double Franka",
    "robotwin_ur5": "Double UR",
    "robotwin_agilex": "Double AgileX",
    "mana_desktop": "Double ARX",
    "robocasa": "Single Franka",
    "LQ_DEX_HAND": "DexHand",
    "airbot_play": "AIRBOT Play",
    "galaxea_lerobot_v21": "Galaxea R1 Lite",
    "realomin_umi": "GenDAS Gripper",
    "robocoin_aitbot_mmk2": "Airbot MMK2",
    "robocoin_aloha": "Agilex Split ALOHA",
    "robocoin_alpha_bot": "Agilex Split ALOHA",
    "robocoin_cobot": "Agilex Cobot Magic",
    "robocoin_galaxea_r1_lite": "Galaxea R1 Lite",
    "robocoin_leju": "Leju Kuavo 4",
    "robocoin_realman_rmc": "Realman RMC-AIDA-L",
    "robomind_agilex_mobile": "AgileX Cobot Magic",
    "robomind_franka": "Franka",
    "robomind_tienkung_gello": "Tien Kung",
    "robomind_ur": "UR5e",
    "robomind_v2_0_agilex": "AgileX Cobot Magic",
    "robomind_v2_0_agilex_mobile": "AgileX Cobot Magic",
    "robomind_v2_0_ark": "ARK",
    "robomind_v2_0_ark_mobile": "ARK Mobile",
    "robomind_v2_0_franka": "Franka",
    "robomind_v2_0_franka_sim": "Franka",
    "robomind_v2_0_tianyi": "Tian Yi",
    "robomind_v2_0_tianyi_mobile": "Tian Yi",
    "robomind_v2_0_tienkung": "Tien Kung",
    "robomind_v2_0_tienkung_sim": "Tien Kung",
    "robomind_v2_0_ur5": "UR5e",
    "robomind_v2_0_ur5_dex": "UR5e",
    "RoboBrain-X0_agilex": "AgileX Cobot Magic",
    "RoboBrain-X0_r1lite": "Galaxea R1 Lite",
    "VISTA-UMI-5K": "UMI",
    "umi_benchmark_v1": "UMI",
}
EMBODIMENT_NAMES = {
    "CX001": "X2 Turtle Car",
    "FX001": "X2 Mobile Frame",
    "CX002": "X2 CX002",
    "EX001": "X2 EX001",
    "FX001_DESKTOP": "X2 Desktop",
    "DESKTOP": "X2 EX001 Desktop",
    "HANDHOLD_OLD": "X2 Handhold",
    "RD001": "X2 UMI",
}
