import { ChevronLeft, ChevronRight } from 'lucide-react';

import { Button } from '@/components/ui/button';
import { cn } from '@/lib/utils';

interface PaginationBarProps {
	page: number;
	pageSize: number;
	total: number;
	onPageChange: (page: number) => void;
	className?: string;
	/** 精简模式：仅显示“第 X / Y 页”，用于空间受限的侧栏。 */
	compact?: boolean;
}

/**
 * 简易分页条：显示“共 N 条 · 第 X / Y 页”并提供上/下页按钮。
 * 页码从 1 开始，越界时按钮自动禁用。
 */
export function PaginationBar({
	page,
	pageSize,
	total,
	onPageChange,
	className,
	compact = false,
}: PaginationBarProps) {
	const totalPages = Math.max(1, Math.ceil(total / pageSize));
	const prevDisabled = page <= 1;
	const nextDisabled = page >= totalPages;

	return (
		<div className={cn('flex items-center justify-between gap-2', className)}>
			<span className="min-w-0 truncate text-xs text-ink-500">
				{compact
					? `第 ${page} / ${totalPages} 页`
					: `共 ${total} 条 · 第 ${page} / ${totalPages} 页`}
			</span>
			<div className="flex shrink-0 items-center gap-1">
				<Button
					type="button"
					variant="ghost"
					size="icon-sm"
					onClick={() => onPageChange(page - 1)}
					disabled={prevDisabled}
					aria-label="上一页"
					className="text-ink-500 hover:text-ink-900 disabled:opacity-40"
				>
					<ChevronLeft aria-hidden="true" />
				</Button>
				<Button
					type="button"
					variant="ghost"
					size="icon-sm"
					onClick={() => onPageChange(page + 1)}
					disabled={nextDisabled}
					aria-label="下一页"
					className="text-ink-500 hover:text-ink-900 disabled:opacity-40"
				>
					<ChevronRight aria-hidden="true" />
				</Button>
			</div>
		</div>
	);
}
