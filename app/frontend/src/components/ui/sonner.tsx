import { Toaster as Sonner, type ToasterProps } from 'sonner';

// shadcn/ui Sonner: small notices in ink with a rose edge.
export function Toaster(props: ToasterProps) {
  return (
    <Sonner
      position="bottom-center"
      offset={96}
      mobileOffset={88}
      toastOptions={{ unstyled: true, classNames: { toast: 'cs-toast', title: 'cs-toast__t', description: 'cs-toast__d', icon: 'cs-toast__i' } }}
      {...props}
    />
  );
}
