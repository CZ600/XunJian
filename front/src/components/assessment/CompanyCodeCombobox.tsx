import { ChevronDown, Search } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';

import { Input } from '@/components/ui/input';
import {
	Popover,
	PopoverContent,
	PopoverTrigger,
} from '@/components/ui/popover';
import { TEST_COMPANIES, type TestCompany } from '@/data/testCompanies';
import { cn } from '@/lib/utils';

export interface CompanyCodeComboboxProps {
	/** 当前公司代码（受控）。 */
	value: string;
	/** 公司代码变化回调。 */
	onChange: (code: string) => void;
	/** 选中某家公司时回调，用于自动回填公司名称。 */
	onSelectCompany: (company: TestCompany) => void;
}

/** 下拉列表分组字母表（非 A-Z 开头的候选统一归入 # 组）。 */
const GROUP_LETTERS = [
	...'ABCDEFGHIJKLMNOPQRSTUVWXYZ',
	'#',
];

/**
 * 公司代码 combobox：可手动输入，也可从信息库索引中的全部公司下拉选择。
 * 列表数据来自 @/data/testCompanies（由 scripts/indexing/export_company_list.py
 * 从 output/toc_extract 索引目录自动生成，含公司名称与拼音标注）。
 *
 * 搜索支持：
 * - 展开面板内置搜索框：按证券代码或公司名称进行子串过滤，关键词可用空格分隔做多段 AND 匹配；
 * - 触发器输入框文本同样参与过滤（名称/代码/行业的子串模糊匹配 + 拼音检索）；
 * - 下拉面板按拼音首字母 A-Z 分组（固定顺序，并含 # 组），提供右侧字母条快速跳转。
 * 选中后自动通过 onSelectCompany 回填公司名称；手动输入非列表内代码不受影响。
 */
export function CompanyCodeCombobox({
	value,
	onChange,
	onSelectCompany,
}: CompanyCodeComboboxProps) {
	const [open, setOpen] = useState(false);
	const [query, setQuery] = useState('');
	const [listSearch, setListSearch] = useState('');
	const [activeIndex, setActiveIndex] = useState(0);
	const inputRef = useRef<HTMLInputElement>(null);
	const listRef = useRef<HTMLDivElement>(null);
	const groupHeadRefs = useRef<Record<string, HTMLDivElement | null>>({});

	const handleOpenChange = (nextOpen: boolean) => {
		if (nextOpen) {
			// 通过触发器重新打开时展示完整列表，避免已选代码继续充当
			// 搜索词而把其他公司全部过滤掉。键盘输入触发打开不走这里。
			setQuery('');
			setListSearch('');
			setActiveIndex(
				Math.max(0, TEST_COMPANIES.findIndex((company) => company.code === value)),
			);
		}
		setOpen(nextOpen);
	};

	// 根据输入框文本（query：触发器输入）与展开面板内搜索框（listSearch）
	// 过滤候选：空格拆分为多个关键词，全部命中才保留；为空时展示全部公司。
	// 面板内搜索框仅匹配证券代码与公司名称。
	const filtered = useMemo(() => {
		const tokens = `${query} ${listSearch}`
			.trim()
			.toLowerCase()
			.split(/\s+/)
			.filter(Boolean);
		if (tokens.length === 0) return TEST_COMPANIES;
		return TEST_COMPANIES.filter((company) =>
			tokens.every((token) =>
				`${company.code} ${company.name}`.toLowerCase().includes(token),
			),
		);
	}, [query, listSearch]);

	// 把过滤结果按拼音首字母分组，并记录每组在扁平序列中的起始下标，
	// 供键盘导航（activeIndex 对齐 filtered）与字母条跳转共用。
	// 分组顺序固定按 GROUP_LETTERS（A-Z + #）输出，与右侧字母条一致，
	// 组内保持数据源代码升序。
	const groups = useMemo(() => {
		const byLetter = new Map<
			string,
			{ letter: string; items: TestCompany[]; offset: number }
		>();
		filtered.forEach((company, index) => {
			const raw = company.pinyinShort?.[0]?.toUpperCase() ?? '#';
			const letter = /[A-Z]/.test(raw) ? raw : '#';
			let group = byLetter.get(letter);
			if (!group) {
				group = { letter, items: [], offset: index };
				byLetter.set(letter, group);
			}
			group.items.push(company);
		});
		const letters = new Set(byLetter.keys());
		return GROUP_LETTERS.filter((letter) => letters.has(letter)).map(
			(letter) => byLetter.get(letter)!,
		);
	}, [filtered]);

	useEffect(() => {
		if (!open) {
			setQuery(value);
			setListSearch('');
			setActiveIndex(0);
		}
	}, [open, value]);

	// 键盘导航：箭头上下移动、回车确认、Esc 关闭。
	const handleKeyDown = (event: React.KeyboardEvent<HTMLInputElement>) => {
		if (event.key === 'ArrowDown') {
			event.preventDefault();
			setOpen(true);
			setActiveIndex((idx) => Math.min(idx + 1, filtered.length - 1));
		} else if (event.key === 'ArrowUp') {
			event.preventDefault();
			setActiveIndex((idx) => Math.max(idx - 1, 0));
		} else if (event.key === 'Enter' && open && filtered[activeIndex]) {
			event.preventDefault();
			selectCompany(filtered[activeIndex]);
		} else if (event.key === 'Escape') {
			setOpen(false);
		}
	};

	const selectCompany = (company: TestCompany) => {
		onChange(company.code);
		onSelectCompany(company);
		setQuery(company.code);
		setOpen(false);
		inputRef.current?.focus();
	};

	const scrollToLetter = (letter: string) => {
		groupHeadRefs.current[letter]?.scrollIntoView({ block: 'nearest' });
	};

	const availableLetters = useMemo(
		() => new Set(groups.map((group) => group.letter)),
		[groups],
	);

	return (
		<Popover open={open} onOpenChange={handleOpenChange}>
			<div className="relative">
				<PopoverTrigger asChild>
					<Input
						ref={inputRef}
						id="company-code"
						value={open ? query : value}
						onChange={(event) => {
							setQuery(event.target.value);
							if (!open) setOpen(true);
							// 实时同步到受控值，保证手动输入非列表内代码也能提交。
							onChange(event.target.value);
						}}
						onFocus={() => {
							// 注意：这里不要 setOpen(true)。Radix PopoverTrigger 自带
							// 点击切换逻辑（onOpenToggle），onFocus 抢先打开后，
							// 随后的 click 会被当作“点击已打开的触发器”而关闭，
							// 导致第一次点击闪开又收起。打开交由点击切换处理。
							setQuery(value);
						}}
						onKeyDown={handleKeyDown}
						placeholder="例如：000038.SZ"
						maxLength={64}
						required
						className="mc-create-task-control h-14 pr-10"
						autoComplete="off"
						aria-autocomplete="list"
						aria-expanded={open}
						aria-controls="company-code-listbox"
						role="combobox"
					/>
				</PopoverTrigger>
				<ChevronDown
					className={cn(
						'pointer-events-none absolute top-1/2 right-3 size-4 -translate-y-1/2 text-slate-400 transition-transform',
						open && 'rotate-180',
					)}
				/>
			</div>
			<PopoverContent
				align="start"
				className="w-(--radix-popover-trigger-width) min-w-72 p-0"
				onOpenAutoFocus={(event) => event.preventDefault()}
			>
				{/* 面板内搜索框：按证券代码或公司名称过滤列表 */}
				<div className="relative border-b border-slate-200/70 p-2">
					<Search className="pointer-events-none absolute top-1/2 left-4 size-4 -translate-y-1/2 text-slate-400" />
					<Input
						id="company-code-list-search"
						value={listSearch}
						onChange={(event) => setListSearch(event.target.value)}
						placeholder="按证券代码或公司名称搜索"
						className="h-9 pl-9 text-sm"
						autoComplete="off"
						aria-label="筛选公司列表"
					/>
				</div>
				{filtered.length === 0 ? (
					<div className="flex items-center gap-2 px-3 py-2.5 text-xs text-slate-400">
						<Search className="size-3.5" />
						未匹配到信息库公司，可直接输入代码
					</div>
				) : (
					<div className="relative">
						<div
							ref={listRef}
							id="company-code-listbox"
							role="listbox"
							className="max-h-72 overflow-y-auto p-1 pr-5"
						>
							{groups.map((group) => (
								<div key={group.letter}>
									<div
										ref={(el) => {
											groupHeadRefs.current[group.letter] = el;
										}}
										className="sticky top-0 z-1 rounded-sm bg-slate-100/95 px-2 py-0.5 text-[10px] font-semibold tracking-wider text-slate-500"
									>
										{group.letter}
									</div>
									{group.items.map((company, offset) => {
										const index = group.offset + offset;
										const selected = company.code === value;
										const active = index === activeIndex;
										return (
											<button
												key={company.code}
												type="button"
												role="option"
												aria-selected={selected}
												onMouseEnter={() => setActiveIndex(index)}
												onClick={() => selectCompany(company)}
												className={cn(
													'flex w-full items-center justify-between gap-3 rounded-md px-2.5 py-2 text-left text-sm transition-colors',
													active
														? 'bg-blue-50 text-blue-700'
														: 'text-slate-700 hover:bg-slate-50',
												)}
											>
												<span className="flex min-w-0 items-center gap-2">
													<span
														className={cn(
															'font-mono text-xs',
															selected ? 'text-blue-600' : 'text-slate-500',
														)}
													>
														{company.code}
													</span>
													<span className="truncate">{company.name}</span>
												</span>
												{company.industry && (
													<span className="shrink-0 text-xs text-slate-400">
														{company.industry}
													</span>
												)}
											</button>
										);
									})}
								</div>
							))}
						</div>
						{/* A-Z 字母条：点击滚动到对应分组首部 */}
						<div
							aria-hidden
							className="absolute inset-y-1 right-0.5 flex w-4 flex-col items-center justify-center"
						>
							{GROUP_LETTERS.filter((letter) =>
								availableLetters.has(letter),
							).map((letter) => (
								<button
									key={letter}
									type="button"
									tabIndex={-1}
									onMouseDown={(event) => event.preventDefault()}
									onClick={() => scrollToLetter(letter)}
									className="cursor-pointer text-[10px] leading-[1.15] text-slate-400 hover:text-blue-600"
								>
									{letter}
								</button>
							))}
						</div>
					</div>
				)}
			</PopoverContent>
		</Popover>
	);
}
