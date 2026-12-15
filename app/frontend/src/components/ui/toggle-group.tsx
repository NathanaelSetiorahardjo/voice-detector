import * as ToggleGroupPrimitive from '@radix-ui/react-toggle-group';
import type { ComponentProps } from 'react';
import { cn } from '@/lib/utils';

// shadcn/ui ToggleGroup (Radix): a pill of segments, the chosen one filled with ink.
export function ToggleGroup({ className, ...props }: ComponentProps<typeof ToggleGroupPrimitive.Root>) {
  return (
    <ToggleGroupPrimitive.Root
      data-slot="toggle-group"
      className={cn('inline-flex overflow-hidden rounded-full border-2 border-ink bg-card', className)}
      {...props}
    />
  );
}

export function ToggleGroupItem({ className, ...props }: ComponentProps<typeof ToggleGroupPrimitive.Item>) {
  return (
    <ToggleGroupPrimitive.Item
      data-slot="toggle-group-item"
      className={cn(
        'min-h-8 min-w-10 cursor-pointer px-3 text-[13px] font-semibold text-ink transition-colors',
        'data-[state=on]:bg-ink data-[state=on]:text-paper',
        'focus-visible:outline-3 focus-visible:-outline-offset-3 focus-visible:outline-syn',
        className,
      )}
      {...props}
    />
  );
}
