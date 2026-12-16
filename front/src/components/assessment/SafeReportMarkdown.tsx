import { cjk } from '@streamdown/cjk';
import { Streamdown } from 'streamdown';

const REPORT_ELEMENTS = [
	'h1',
	'h2',
	'h3',
	'h4',
	'h5',
	'h6',
	'p',
	'br',
	'strong',
	'em',
	'del',
	'blockquote',
	'ul',
	'ol',
	'li',
	'hr',
	'pre',
	'code',
	'a',
	'table',
	'thead',
	'tbody',
	'tr',
	'th',
	'td',
] as const;

function safeReportUrl(url: string): string {
	try {
		const parsed = new URL(url);
		return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? url : '';
	} catch {
		return '';
	}
}

export function SafeReportMarkdown({ content }: { content: string }) {
	return (
		<Streamdown
			mode="static"
			plugins={{ cjk }}
			controls={false}
			skipHtml
			allowedElements={REPORT_ELEMENTS}
			unwrapDisallowed
			urlTransform={safeReportUrl}
			linkSafety={{ enabled: true }}
			className="prose prose-slate max-w-none prose-headings:scroll-mt-6 prose-a:break-all prose-table:block prose-table:overflow-x-auto"
		>
			{content}
		</Streamdown>
	);
}
