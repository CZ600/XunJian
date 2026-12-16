import { client } from './client';
import type { SkillDetailResponse, SkillLibraryResponse } from '@/types/skill';

const SKILLS_PATH = '/api/skills';

/** Skill 库列表（全部内置 Skill 的元数据 + 未绑定 Skill 的验证组）。 */
async function getLibrary(): Promise<SkillLibraryResponse> {
	return client.get<SkillLibraryResponse>(SKILLS_PATH);
}

/** 单个 Skill 详情（SKILL.md 正文 + references 指导文件全文）。 */
async function getDetail(skillName: string): Promise<SkillDetailResponse> {
	return client.get<SkillDetailResponse>(
		`${SKILLS_PATH}/${encodeURIComponent(skillName)}`,
	);
}

export const skillApi = {
	getLibrary,
	getDetail,
};
