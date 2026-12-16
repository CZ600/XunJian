/**
 * Skill 库相关的响应类型，与后端 schemas.py 的 Skill 库模型一一对应。
 */

/** Skill 库列表条目：单个内置核查 Skill 的元数据与绑定关系。 */
export interface SkillListItem {
	/** Skill 目录名（即 frontmatter name）。 */
	name: string;
	/** 界面显示名（agents/openai.yaml，缺省回退验证组名）。 */
	display_name: string;
	/** SKILL.md frontmatter 的用途描述。 */
	description: string;
	/** 绑定验证组的稳定标识。 */
	group_key: string;
	/** 绑定验证组的中文名。 */
	group_label: string;
	/** 该 Skill 覆盖的一级风险类型。 */
	primary_categories: string[];
	/** references/ 下指导文件名清单。 */
	reference_names: string[];
}

/** 未绑定 Skill 的验证组摘要。 */
export interface SkillGroupSummary {
	key: string;
	label: string;
	primary_categories: string[];
}

/** Skill 库列表响应。 */
export interface SkillLibraryResponse {
	skills: SkillListItem[];
	groups_without_skill: SkillGroupSummary[];
}

/** 单个 references 指导文件的全文。 */
export interface SkillReferenceItem {
	/** references/ 下的文件名。 */
	filename: string;
	/** 文件全文（Markdown）。 */
	markdown: string;
}

/** 单个 Skill 的详情。 */
export interface SkillDetailResponse extends Omit<SkillListItem, 'reference_names'> {
	/** SKILL.md 正文（frontmatter 之后的部分）。 */
	skill_markdown: string;
	/** references/ 指导文件全文清单。 */
	references: SkillReferenceItem[];
}
