import { Slot } from '@radix-ui/react-slot';
import { cva, type VariantProps } from 'class-variance-authority';
import type { ComponentProps } from 'react';
import { cn } from '@/lib/utils';

// shadcn/ui Button, restyled: ink outline, hard offset shadow, Fredoka One label.
const buttonVariants = cva(
  'inline-flex items-center justify-center gap-2 whitespace-nowrap font-display cursor-pointer select-none ' +
    'border-2 border-ink rounded-2xl transition-[transform,box-shadow,background-color] duration-100 ' +
    'focus-visible:outline-3 focus-visible:outline-offset-2 focus-visible:outline-syn ' +
    'active:translate-x-[2px] active:translate-y-[2px] disabled:pointer-events-none disabled:opacity-50',
  {
    variants: {
      variant: {
        default: 'bg-ink text-paper shadow-[3px_3px_0_var(--color-rose)] active:shadow-[1px_1px_0_var(--color-rose)]',
        outline: 'bg-card text-ink shadow-[3px_3px_0_var(--color-ink)] active:shadow-[1px_1px_0_var(--color-ink)] hover:bg-white',
        link: 'border-0 rounded-none shadow-none bg-transparent px-0 font-sans font-semibold underline underline-offset-4 active:translate-0',
      },
      size: {
        default: 'min-h-11 px-4 text-[15.5px]',
        sm: 'min-h-9 px-3 text-sm',
      },
    },
    defaultVariants: { variant: 'default', size: 'default' },
  },
);

export function Button({
  className,
  variant,
  size,
  asChild = false,
  ...props
}: ComponentProps<'button'> & VariantProps<typeof buttonVariants> & { asChild?: boolean }) {
  const Comp = asChild ? Slot : 'button';
  return <Comp data-slot="button" className={cn(buttonVariants({ variant, size, className }))} {...props} />;
}
