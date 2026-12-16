/**
 * 新建研判任务时下拉选择的公司列表。
 *
 * 当前为随仓库附带的示例公司，与示例公司信息库中的 10 家公司一致。
 * 公司信息库变更后，运行 scripts/indexing/export_company_list.py 重新生成，
 * 不要手工编辑本文件。
 */

export interface TestCompany {
	/** 证券代码，例如 000036.SZ。 */
	code: string;
	/** 公司全称。 */
	name: string;
	/** 所属行业（申万行业映射表）；无归属时为空串。 */
	industry: string;
	/** 名称全拼连写（小写），供拼音模糊搜索。 */
	pinyin: string;
	/** 拼音首字母串，同时是其 A-Z 分组依据（首字母大写）。 */
	pinyinShort: string;
}

/** 全部公司，按证券代码升序排列。 */
export const TEST_COMPANIES: readonly TestCompany[] = [
	{ code: '000005.SZ', name: '深圳世纪星源股份有限公司', industry: '环境与设施服务', pinyin: 'shenzhenshijixingyuangufenyouxiangongsi', pinyinShort: 'szsjxygfyxgs' },
	{ code: '000036.SZ', name: '华联控股股份有限公司', industry: '房地产开发', pinyin: 'hualiankonggugufenyouxiangongsi', pinyinShort: 'hlkggfyxgs' },
	{ code: '002264.SZ', name: '新华都科技股份有限公司', industry: '互联网软件与服务', pinyin: 'xinhuadoukejigufenyouxiangongsi', pinyinShort: 'xhdkjgfyxgs' },
	{ code: '301395.SZ', name: '惠州仁信新材料股份有限公司', industry: '基础化工', pinyin: 'huizhourenxinxincailiaogufenyouxiangongsi', pinyinShort: 'hzrxxclgfyxgs' },
	{ code: '301509.SZ', name: '金凯（辽宁）生命科技股份有限公司', industry: '西药', pinyin: 'jinkai（liaoning）shengmingkejigufenyouxiangongsi', pinyinShort: 'jk（ln）smkjgfyxgs' },
	{ code: '600306.SH', name: '沈阳商业城股份有限公司', industry: '百货商店', pinyin: 'shenyangshangyechenggufenyouxiangongsi', pinyinShort: 'sysycgfyxgs' },
	{ code: '600647.SH', name: '上海同达创业投资股份有限公司', industry: '食品分销商', pinyin: 'shanghaitongdachuangyetouzigufenyouxiangongsi', pinyinShort: 'shtdcytzgfyxgs' },
	{ code: '603555.SH', name: '贵人鸟股份有限公司', industry: '农产品', pinyin: 'guirenniaogufenyouxiangongsi', pinyinShort: 'grngfyxgs' },
	{ code: '688479.SH', name: '用友汽车信息科技（上海）股份有限公司', industry: '应用软件', pinyin: 'yongyouqichexinxikeji（shanghai）gufenyouxiangongsi', pinyinShort: 'yyqcxxkj（sh）gfyxgs' },
	{ code: '872931.BJ', name: '无锡鼎邦换热设备股份有限公司', industry: '工业机械', pinyin: 'wuxidingbanghuanreshebeigufenyouxiangongsi', pinyinShort: 'wxdbhrsbgfyxgs' },
] as const;

/** 按证券代码精确匹配公司，找不到返回 null。 */
export function findTestCompanyByCode(code: string): TestCompany | null {
	const trimmed = code.trim();
	if (!trimmed) return null;
	return TEST_COMPANIES.find((item) => item.code === trimmed) ?? null;
}
