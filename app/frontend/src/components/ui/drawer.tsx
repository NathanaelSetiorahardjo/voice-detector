import type { ComponentProps } from 'react';
import { Drawer as DrawerPrimitive } from 'vaul';
import { cn } from '@/lib/utils';

// shadcn/ui Drawer (Vaul): a bottom sheet you can drag down to close.
export const Drawer = (props: ComponentProps<typeof DrawerPrimitive.Root>) => <DrawerPrimitive.Root {...props} />;
export const DrawerTrigger = DrawerPrimitive.Trigger;
export const DrawerTitle = DrawerPrimitive.Title;
export const DrawerDescription = DrawerPrimitive.Description;

export function DrawerContent({ className, children, ...props }: ComponentProps<typeof DrawerPrimitive.Content>) {
  return (
    <DrawerPrimitive.Portal>
      <DrawerPrimitive.Overlay className="fixed inset-0 z-40 bg-ink/40" />
      <DrawerPrimitive.Content
        className={cn(
          'fixed inset-x-0 bottom-0 z-50 flex max-h-[85vh] flex-col rounded-t-[26px] border-t-2 border-ink bg-paper',
          'outline-none',
          className,
        )}
        {...props}
      >
        <div className="mx-auto mt-2.5 mb-1 h-1.5 w-11 shrink-0 rounded-full bg-dusk/60" aria-hidden="true" />
        {children}
      </DrawerPrimitive.Content>
    </DrawerPrimitive.Portal>
  );
}
